#![allow(
    clippy::too_many_lines,
    reason = "unit tests build multi-op lowering fixtures inline"
)]

use std::collections::BTreeSet;

use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlock, RCallee, RTerm, ValueDef, ValueId};
use mires_jsast::jsast;
use mires_object::index_vec::IndexVec;
use mires_object::item::{ItemSummary, JsName};
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AbiSignature, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, FnBody, ItemId,
    Signature, StandardOperation,
};
use mires_object::jir::types::{
    FieldDescriptor, FieldKey, HeapAllocator, IntFacts, JsFacts, LayoutFacts, PointerForm,
    StructCandidate, TypeDescriptor, TypeId, TypeKind, VariantDescriptor,
};

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::HeapPlan;
use crate::lower::js::{host, unsize};
use crate::lower::LowerInput;
use crate::opts::Profile;

fn mk_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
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
            is_indirect,
            needs_clone: is_indirect,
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

fn lower_func(interns: &Interns, func: &Func, heap: &HeapPlan) -> String {
    let body = Body::Function(FnBody {
        item: func.item,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
        signature: func.sig.clone(),
    });
    let summary = ItemSummary::synthetic_available(JsName::from("test_fn"), None);
    let js_name = JsName::new("test_fn".to_owned());
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
    let items = host::ItemIndex::new();
    let vtables = unsize::VtableIndex::new();
    let _plans_1 = crate::lower::WholeProgramPlans {
        items: &items,
        drop_glue: host::EMPTY_DROP_GLUE,
        vtables: &vtables,
        byte_views: ByteViewPlan::ProxyFreeElideScalar,
        heap,
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &js_name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns,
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
        .expect("valid test func");
    jsast::stmt_to_string(
        &crate::lower::lower_func_probe(&input, &verified)
            .expect("lower")
            .decl,
    )
}

#[test]
fn phase1b_lowers_packed_vec_monomorphic_ta_and_fast_vec_resize() {
    let mut interns = Interns::new();
    let sym = interns.intern_str("std_hook");
    let resize_sym = interns.intern_str("alloc$vec$Vec$resize$h1");
    let len_key = interns.intern_str("len");
    let x_key = interns.intern_str("x");
    let none_name = interns.intern_str("None");
    let some_name = interns.intern_str("Some");
    let f0_name = interns.intern_str("_0");

    let unit = TypeId(1);
    let u8_ty = TypeId(2);
    let usize_ty = TypeId(3);
    let obj_ty = TypeId(4);
    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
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
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 5,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: x_key,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(x_key),
                    ty: usize_ty,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
        true,
    ));

    let mk_vec = |interns: &mut Interns, vid: u128, rid: u128, elem: TypeId| {
        let mut vd = mk_desc(
            vid,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: vec![elem],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: len_key,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(len_key),
                        ty: usize_ty,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            12,
            true,
        );
        vd.struct_meta_mut().unwrap().candidate = StructCandidate::Vec(HeapAllocator::Global);
        interns.types.insert(vd);
        let mut rd = mk_desc(
            rid,
            TypeKind::Reference {
                pointee: TypeId(vid),
                mutable: true,
            },
            4,
            false,
        );
        rd.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(rd);
        (TypeId(vid), TypeId(rid))
    };

    let (vec_u8, ref_vec_u8) = mk_vec(&mut interns, 10, 11, u8_ty);
    let (vec_obj, ref_vec_obj) = mk_vec(&mut interns, 12, 13, obj_ty);

    let opt_obj = TypeId(14);
    let mut opt_desc = mk_desc(
        14,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 7,
            },
            args: vec![obj_ty],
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
                            ty: obj_ty,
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
        8,
        false,
    );
    opt_desc.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    let opt_id = opt_desc.id;
    interns.types.insert(opt_desc);
    interns.types.set_specialized_enum_repr(
        opt_id,
        mires_object::jir::types::SpecializedEnumRepr::NullNiche {
            none_variant: mires_object::jir::types::VariantIdx(0),
            some_variant: mires_object::jir::types::VariantIdx(1),
        },
    );

    let mut heap = HeapPlan::test_unregistered()
        .with_native_string(false)
        .with_packed_arr_vec_types(BTreeSet::from([vec_obj]));

    let std_call = |res, op, args, name| Op {
        result: res,
        origin: OriginId(0),
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 99,
                    },
                    instantiation: 1,
                },
                link_name: name,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(op),
        },
    };

    // 1. Vec<u8>: with_capacity(n), zeroed(n), push(b), resize(n, b)
    let f_u8 = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 1,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ref_vec_u8, usize_ty, u8_ty],
            result: unit,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            ValueDef {
                ty: ref_vec_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: usize_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: u8_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: vec_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: vec_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2)],
            plain_ops: vec![
                std_call(
                    Some(ValueId(3)),
                    StandardOperation::NativeVecWithCapacity,
                    vec![ValueId(1)],
                    sym,
                ),
                std_call(
                    Some(ValueId(4)),
                    StandardOperation::NativeVecFromElemZeroed,
                    vec![ValueId(1)],
                    sym,
                ),
                std_call(
                    None,
                    StandardOperation::NativeVecPush,
                    vec![ValueId(0), ValueId(2)],
                    sym,
                ),
                std_call(
                    None,
                    StandardOperation::VecResize,
                    vec![ValueId(0), ValueId(1), ValueId(2)],
                    resize_sym,
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };
    let js_u8 = lower_func(&interns, &f_u8, &heap);
    assert!(js_u8.contains("__rt.nv_with_cap_u8("), "{js_u8}");
    assert!(js_u8.contains("__rt.nv_zeroed_u8("), "{js_u8}");
    assert!(js_u8.contains("__rt.nv_grow_u8("), "{js_u8}");
    assert!(js_u8.contains("__rt.nv_reserve_u8("), "{js_u8}");
    assert!(js_u8.contains(".buf.fill("), "{js_u8}");
    assert!(!js_u8.contains("nv_grow_one_ta"), "{js_u8}");
    assert!(!js_u8.contains("nv_with_cap_ta"), "{js_u8}");
    assert!(!js_u8.contains("nv_zeroed_ta"), "{js_u8}");
    assert!(!js_u8.contains("alloc$vec$Vec$resize$h1"), "{js_u8}");

    // 2. Packed Vec<Obj>: new, with_capacity(16), push, pop, reserve, shrink_to
    let f_obj = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 2,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ref_vec_obj, obj_ty, usize_ty],
            result: opt_obj,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            ValueDef {
                ty: ref_vec_obj,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: obj_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: usize_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: usize_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: vec_obj,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: vec_obj,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: opt_obj,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2)],
            plain_ops: vec![
                Op {
                    result: Some(ValueId(3)),
                    origin: OriginId(0),
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: 16,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                },
                std_call(
                    Some(ValueId(4)),
                    StandardOperation::NativeVecNew,
                    vec![],
                    sym,
                ),
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::StoreThrough {
                        ptr: ValueId(0),
                        v: ValueId(4),
                    },
                },
                std_call(
                    Some(ValueId(5)),
                    StandardOperation::NativeVecWithCapacity,
                    vec![ValueId(3)],
                    sym,
                ),
                std_call(
                    None,
                    StandardOperation::NativeVecReserve,
                    vec![ValueId(0), ValueId(2), ValueId(3)],
                    sym,
                ),
                std_call(
                    None,
                    StandardOperation::NativeVecShrinkTo,
                    vec![ValueId(0), ValueId(2)],
                    sym,
                ),
                std_call(
                    None,
                    StandardOperation::NativeVecPush,
                    vec![ValueId(0), ValueId(1)],
                    sym,
                ),
                std_call(
                    Some(ValueId(6)),
                    StandardOperation::NativeVecPop,
                    vec![ValueId(0)],
                    sym,
                ),
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::StoreThrough {
                        ptr: ValueId(0),
                        v: ValueId(5),
                    },
                },
            ],
            term: RTerm::Return(Some(ValueId(6))),
        }]),
    };
    let js_packed = lower_func(&interns, &f_obj, &heap);
    assert!(
        js_packed.contains("buf: []") || js_packed.contains("= [];"),
        "{js_packed}"
    );
    assert!(js_packed.contains(".push("), "{js_packed}");
    assert!(js_packed.contains(".pop()"), "{js_packed}");
    assert!(!js_packed.contains("new Array("), "{js_packed}");
    assert!(!js_packed.contains("nv_grow_one_arr"), "{js_packed}");
    assert!(!js_packed.contains("nv_reserve_arr"), "{js_packed}");
    assert!(!js_packed.contains("nv_shrink_arr"), "{js_packed}");
    assert!(!js_packed.contains("_nv_ea"), "{js_packed}");

    // 3. Non-TA VecResize (Vec<Obj>) must NOT be intercepted as TypedArray fill
    heap = heap.with_packed_arr_vec_types(BTreeSet::new());
    let f_obj_resize = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 3,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ref_vec_obj, usize_ty, obj_ty],
            result: unit,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            ValueDef {
                ty: ref_vec_obj,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: usize_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: obj_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2)],
            plain_ops: vec![std_call(
                None,
                StandardOperation::VecResize,
                vec![ValueId(0), ValueId(1), ValueId(2)],
                resize_sym,
            )],
            term: RTerm::Return(None),
        }]),
    };
    let js_obj_resize = lower_func(&interns, &f_obj_resize, &heap);
    assert!(
        js_obj_resize.contains("alloc$vec$Vec$resize$h1("),
        "{js_obj_resize}"
    );
}

fn lower_func_bstr(
    interns: &Interns,
    func: &Func,
    heap: &HeapPlan,
    byte_views: ByteViewPlan,
    items: &host::ItemIndex,
    ascii: Option<&crate::analysis::ascii::AsciiFacts>,
) -> String {
    let body = Body::Function(FnBody {
        item: func.item,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
        signature: func.sig.clone(),
    });
    let summary = ItemSummary::synthetic_available(JsName::from("test_fn"), None);
    let js_name = JsName::new("test_fn".to_owned());
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
    let vtables = unsize::VtableIndex::new();
    let func_ascii = ascii.map(|a| a.for_item(&js_name));
    let plans = crate::lower::WholeProgramPlans {
        items,
        drop_glue: host::EMPTY_DROP_GLUE,
        vtables: &vtables,
        byte_views,
        heap,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &js_name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        origin_object: None,
        interns,
        table: &interns.types,
        opts: &opts,
        plans: &plans,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::Bytes,
        ascii: func_ascii,
    };
    let verified = func
        .clone()
        .into_verified::<crate::jir::repr::AnyStage>(input.table)
        .expect("valid test func");
    jsast::stmt_to_string(
        &crate::lower::lower_func_probe(&input, &verified)
            .expect("lower")
            .decl,
    )
}

#[test]
fn phase2c_known_ascii_str_and_fast_str_lowerings() {
    let mut interns = Interns::new();
    let sym = interns.intern_str("core$str$hook$h0123456789abcdef");
    let start_key = interns.intern_str("start");
    let none_name = interns.intern_str("None");
    let some_name = interns.intern_str("Some");
    let f0_name = interns.intern_str("_0");
    let lit_lt = interns.intern_str("<");
    let lit_gt = interns.intern_str(">");
    let lit_empty = interns.intern_str("");
    let lit_pat = interns.intern_str("ab");

    let unit = TypeId(1);
    let bool_ty = TypeId(2);
    let usize_ty = TypeId(3);
    let char_ty = TypeId(4);
    let str_ty = TypeId(5);
    let ref_str_ty = TypeId(6);
    let range_from_ty = TypeId(7);
    let opt_str_ty = TypeId(8);
    let string_ty = TypeId(9);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(2, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(4, TypeKind::Char, 4, false));
    let mut str_desc = mk_desc(5, TypeKind::Str, 0, false);
    str_desc.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    interns.types.insert(str_desc);
    let mut ref_str_desc = mk_desc(
        6,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        8,
        false,
    );
    ref_str_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Str);
    interns.types.insert(ref_str_desc);

    interns.types.insert(mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 70,
            },
            args: vec![usize_ty],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: start_key,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(start_key),
                    ty: usize_ty,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        4,
        false,
    ));

    let mut opt_desc = mk_desc(
        8,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 80,
            },
            args: vec![ref_str_ty],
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
                            ty: ref_str_ty,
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
        8,
        false,
    );
    opt_desc.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    let opt_id = opt_desc.id;
    interns.types.insert(opt_desc);
    interns.types.set_specialized_enum_repr(
        opt_id,
        mires_object::jir::types::SpecializedEnumRepr::NullNiche {
            none_variant: mires_object::jir::types::VariantIdx(0),
            some_variant: mires_object::jir::types::VariantIdx(1),
        },
    );

    let mut string_desc = mk_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 90,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: mires_object::index_vec::IndexVec::new(),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        12,
        true,
    );
    string_desc.struct_meta_mut().unwrap().candidate = StructCandidate::String;
    interns.types.insert(string_desc);

    let mut ascii = crate::analysis::ascii::AsciiFacts::default();
    ascii.funcs.insert(
        JsName::new("test_fn".to_owned()),
        BTreeSet::from([ValueId(0)]),
    );

    let heap = HeapPlan::default()
        .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
        .with_native_string(true)
        .with_native_vec(true);

    let std_call = |res, op, args| Op {
        result: res,
        origin: OriginId(0),
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 50,
                    },
                    instantiation: 1,
                },
                link_name: sym,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(op),
        },
    };

    // Params: v0 = known-ASCII &str, v1 = unknown &str, v2 = usize, v3 = RangeFrom<usize>.
    let mut values = vec![
        ValueDef {
            ty: ref_str_ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        },
        ValueDef {
            ty: ref_str_ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        },
        ValueDef {
            ty: usize_ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        },
        ValueDef {
            ty: range_from_ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        },
    ];
    let mut ops = Vec::new();
    let mut push_val = |ty| {
        let id = ValueId(values.len() as u32);
        values.push(ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        id
    };
    let c_lt = push_val(ref_str_ty);
    ops.push(Op {
        result: Some(c_lt),
        origin: OriginId(0),
        kind: OpKind::Const(ConstTree::Str(lit_lt)),
    });
    let c_gt = push_val(ref_str_ty);
    ops.push(Op {
        result: Some(c_gt),
        origin: OriginId(0),
        kind: OpKind::Const(ConstTree::Str(lit_gt)),
    });
    let c_empty = push_val(ref_str_ty);
    ops.push(Op {
        result: Some(c_empty),
        origin: OriginId(0),
        kind: OpKind::Const(ConstTree::Str(lit_empty)),
    });
    let c_pat = push_val(ref_str_ty);
    ops.push(Op {
        result: Some(c_pat),
        origin: OriginId(0),
        kind: OpKind::Const(ConstTree::Str(lit_pat)),
    });
    let c_nl = push_val(char_ty);
    ops.push(Op {
        result: Some(c_nl),
        origin: OriginId(0),
        kind: OpKind::Const(ConstTree::Scalar {
            bits: 10,
            width: mires_object::jir::types::IntWidth::W32,
        }),
    });
    let c_eacute = push_val(char_ty);
    ops.push(Op {
        result: Some(c_eacute),
        origin: OriginId(0),
        kind: OpKind::Const(ConstTree::Scalar {
            bits: 0xe9,
            width: mires_object::jir::types::IntWidth::W32,
        }),
    });
    let c_zero = push_val(usize_ty);
    ops.push(Op {
        result: Some(c_zero),
        origin: OriginId(0),
        kind: OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W32,
        }),
    });

    let r_ascii_known = push_val(bool_ty);
    ops.push(std_call(
        Some(r_ascii_known),
        StandardOperation::StrIsAscii,
        vec![ValueId(0)],
    ));
    let r_ascii_unk = push_val(bool_ty);
    ops.push(std_call(
        Some(r_ascii_unk),
        StandardOperation::StrIsAscii,
        vec![ValueId(1)],
    ));
    let r_bound_known = push_val(bool_ty);
    ops.push(std_call(
        Some(r_bound_known),
        StandardOperation::StrIsCharBoundary,
        vec![ValueId(0), ValueId(2)],
    ));
    let r_get_known = push_val(opt_str_ty);
    ops.push(std_call(
        Some(r_get_known),
        StandardOperation::StrGet,
        vec![ValueId(0), ValueId(3)],
    ));
    let r_lower_known = push_val(string_ty);
    ops.push(std_call(
        Some(r_lower_known),
        StandardOperation::StrToLowercase,
        vec![ValueId(0)],
    ));
    let r_sw1 = push_val(bool_ty);
    ops.push(std_call(
        Some(r_sw1),
        StandardOperation::StrStartsWith,
        vec![ValueId(1), c_lt],
    ));
    let r_ew1 = push_val(bool_ty);
    ops.push(std_call(
        Some(r_ew1),
        StandardOperation::BstrEndsWith,
        vec![ValueId(1), c_gt],
    ));
    let r_sw_empty = push_val(bool_ty);
    ops.push(std_call(
        Some(r_sw_empty),
        StandardOperation::BstrStartsWith,
        vec![ValueId(1), c_empty],
    ));
    let r_find_ch = push_val(usize_ty);
    ops.push(std_call(
        Some(r_find_ch),
        StandardOperation::BstrFindChar,
        vec![ValueId(1), c_zero, ValueId(2), c_nl],
    ));
    let r_rfind_ch = push_val(usize_ty);
    ops.push(std_call(
        Some(r_rfind_ch),
        StandardOperation::BstrRfindChar,
        vec![ValueId(1), c_zero, ValueId(2), c_eacute],
    ));
    let r_find_str = push_val(usize_ty);
    ops.push(std_call(
        Some(r_find_str),
        StandardOperation::BstrFindStr,
        vec![ValueId(1), ValueId(2), ValueId(2), c_pat],
    ));

    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 10,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ref_str_ty, ref_str_ty, usize_ty, range_from_ty],
            result: unit,
            abi: AbiSignature {
                parameters: 4,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(values),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3)],
            plain_ops: ops,
            term: RTerm::Return(None),
        }]),
    };
    let items = host::ItemIndex::new();
    let js = lower_func_bstr(
        &interns,
        &func,
        &heap,
        ByteViewPlan::ProxyFreeElideScalar,
        &items,
        Some(&ascii),
    );
    // KnownAscii elides StrIsAscii, StrIsCharBoundary, StrGet, StrToLowercase on v0.
    assert!(js.contains("__rt._bstr_is_ascii("), "{js}");
    assert!(!js.contains("bstr_boundary"), "{js}");
    assert!(!js.contains("bstr_get_from"), "{js}");
    assert!(!js.contains("bstr_to_lowercase"), "{js}");
    assert!(js.contains(".toLowerCase()"), "{js}");
    // 1-char startsWith/endsWith -> charCodeAt(0) === 60 / charCodeAt(len - 1) === 62.
    assert!(js.contains(".charCodeAt(0) === 60"), "{js}");
    assert!(js.contains("length - 1) === 62"), "{js}");
    // Constant BstrFindChar / BstrRfindChar / BstrFindStr -> inline bounded indexOf / lastIndexOf.
    assert!(!js.contains("bstr_find_char"), "{js}");
    assert!(!js.contains("bstr_rfind_char"), "{js}");
    assert!(!js.contains("bstr_find_str"), "{js}");
    assert!(js.contains(".indexOf(\"\\n\""), "{js}");
    assert!(js.contains(".lastIndexOf(\"\\xc3\\xa9\""), "{js}");
    assert!(js.contains(".indexOf(\"ab\""), "{js}");
}

#[test]
fn bounded_fast_str_find_and_rfind_lowerings_verify_and_execute_in_node() {
    let mut interns = Interns::new();
    let sym = interns.intern_str("core$str$pattern$mires_str_find");
    let lit_ab = interns.intern_str("ab");
    let lit_x = interns.intern_str("x");
    let lit_empty = interns.intern_str("");

    let usize_ty = TypeId(1);
    let char_ty = TypeId(2);
    let str_ty = TypeId(3);
    let ref_str_ty = TypeId(4);

    interns.types.insert(mk_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(2, TypeKind::Char, 4, false));
    let mut str_desc = mk_desc(3, TypeKind::Str, 0, false);
    str_desc.layout = mires_object::jir::types::LayoutFacts::unknown(false);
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
    ref_str_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Str);
    interns.types.insert(ref_str_desc);

    let heap = HeapPlan::default();
    let items = host::ItemIndex::new();

    enum NeedleSpec {
        Param(TypeId),
        ConstChar(u32),
        ConstStr(mires_object::jir::interns::StrId),
    }

    let build_and_lower = |name: &str,
                           id: u64,
                           op: StandardOperation,
                           zero_start: bool,
                           needle: NeedleSpec|
     -> String {
        let mut arg_tys = vec![ref_str_ty];
        if !zero_start {
            arg_tys.push(usize_ty);
        }
        arg_tys.push(usize_ty);
        if let NeedleSpec::Param(ty) = needle {
            arg_tys.push(ty);
        }
        let mut values: Vec<ValueDef> = arg_tys
            .iter()
            .copied()
            .map(|ty| ValueDef {
                ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            })
            .collect();
        let params: Vec<ValueId> = (0..arg_tys.len() as u32).map(ValueId).collect();
        let mut ops = Vec::new();
        let h_v = ValueId(0);
        let (s_v, e_v, next_param) = if zero_start {
            let cz = ValueId(values.len() as u32);
            values.push(ValueDef {
                ty: usize_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
            ops.push(Op {
                result: Some(cz),
                origin: OriginId(0),
                kind: OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
            });
            (cz, ValueId(1), 2u32)
        } else {
            (ValueId(1), ValueId(2), 3u32)
        };
        let n_v = match needle {
            NeedleSpec::Param(_) => ValueId(next_param),
            NeedleSpec::ConstChar(cp) => {
                let v = ValueId(values.len() as u32);
                values.push(ValueDef {
                    ty: char_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                });
                ops.push(Op {
                    result: Some(v),
                    origin: OriginId(0),
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: u128::from(cp),
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                });
                v
            }
            NeedleSpec::ConstStr(sid) => {
                let v = ValueId(values.len() as u32);
                values.push(ValueDef {
                    ty: ref_str_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                });
                ops.push(Op {
                    result: Some(v),
                    origin: OriginId(0),
                    kind: OpKind::Const(ConstTree::Str(sid)),
                });
                v
            }
        };
        let res = ValueId(values.len() as u32);
        values.push(ValueDef {
            ty: usize_ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        ops.push(Op {
            result: Some(res),
            origin: OriginId(0),
            kind: OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: id + 100,
                        },
                        instantiation: 1,
                    },
                    link_name: sym,
                },
                args: vec![h_v, s_v, e_v, n_v],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(op),
            },
        });
        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: id,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: arg_tys.clone(),
                result: usize_ty,
                abi: AbiSignature {
                    parameters: arg_tys.len() as u16,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(values),
            blocks: IndexVec::from(vec![RBlock {
                params,
                plain_ops: ops,
                term: RTerm::Return(Some(res)),
            }]),
        };
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let js_name = JsName::new(name.to_owned());
        let summary = ItemSummary::synthetic_available(js_name.clone(), None);
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let vtables = unsize::VtableIndex::new();
        let _plans_2 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap,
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
            plans: &_plans_2,
            ascii: None,
        };
        let verified = func
            .into_verified::<crate::jir::repr::AnyStage>(input.table)
            .expect("valid test func");
        let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower");
        crate::lower::js::verify_ast::verify_decl(
            &lowered.decl,
            &crate::lower::js::verify_ast::VerifyConfig::default(),
        )
        .unwrap_or_else(|errs| panic!("verify_decl failed for {name}: {errs:?}"));
        jsast::stmt_to_string(&lowered.decl)
    };

    let f_ch_z = build_and_lower(
        "f_ch_z",
        1,
        StandardOperation::BstrFindChar,
        true,
        NeedleSpec::ConstChar(b'\n' as u32),
    );
    let f_ch = build_and_lower(
        "f_ch",
        2,
        StandardOperation::BstrFindChar,
        false,
        NeedleSpec::ConstChar(b'\n' as u32),
    );
    let r_ch_z = build_and_lower(
        "r_ch_z",
        3,
        StandardOperation::BstrRfindChar,
        true,
        NeedleSpec::ConstChar(0xe9),
    );
    let r_ch = build_and_lower(
        "r_ch",
        4,
        StandardOperation::BstrRfindChar,
        false,
        NeedleSpec::ConstChar(b'x' as u32),
    );
    let f_str = build_and_lower(
        "f_str",
        5,
        StandardOperation::BstrFindStr,
        false,
        NeedleSpec::ConstStr(lit_ab),
    );
    let r_str = build_and_lower(
        "r_str",
        6,
        StandardOperation::BstrRfindStr,
        false,
        NeedleSpec::ConstStr(lit_ab),
    );
    let f_str1 = build_and_lower(
        "f_str1",
        7,
        StandardOperation::BstrFindStr,
        false,
        NeedleSpec::ConstStr(lit_x),
    );
    let f_empty = build_and_lower(
        "f_empty",
        8,
        StandardOperation::BstrFindStr,
        false,
        NeedleSpec::ConstStr(lit_empty),
    );
    let d_f_ch = build_and_lower(
        "d_f_ch",
        9,
        StandardOperation::BstrFindChar,
        false,
        NeedleSpec::Param(char_ty),
    );
    let d_r_ch = build_and_lower(
        "d_r_ch",
        10,
        StandardOperation::BstrRfindChar,
        false,
        NeedleSpec::Param(char_ty),
    );
    let d_f_str = build_and_lower(
        "d_f_str",
        11,
        StandardOperation::BstrFindStr,
        false,
        NeedleSpec::Param(ref_str_ty),
    );
    let d_r_str = build_and_lower(
        "d_r_str",
        12,
        StandardOperation::BstrRfindStr,
        false,
        NeedleSpec::Param(ref_str_ty),
    );

    let shim = mires_runtime::runtime_shim::SHIM;
    let script = format!(
        "{shim}\n\
         {f_ch_z}\n{f_ch}\n{r_ch_z}\n{r_ch}\n{f_str}\n{r_str}\n{f_str1}\n{f_empty}\n\
         {d_f_ch}\n{d_r_ch}\n{d_f_str}\n{d_r_str}\n\
         const NF = 4294967295;\n\
         const eq = (a, b, msg) => {{ if (a !== b) throw new Error(msg + ': got ' + a + ', expected ' + b); }};\n\
         // 1. Short & long forward/backward char & str searches with matches outside & straddling slice\n\
         const s1 = 'ab\\nx' + 'z'.repeat(80) + 'ab\\nx';\n\
         eq(f_ch_z(s1, 2), NF, 'f_ch_z miss before \\n');\n\
         eq(f_ch_z(s1, 3), 2, 'f_ch_z hit at end-1');\n\
         eq(f_ch_z(s1, s1.length), 2, 'f_ch_z full');\n\
         eq(f_ch_z(s1, s1.length + 1), NF, 'f_ch_z oob end');\n\
         eq(f_ch(s1, 3, 20), NF, 'f_ch short miss');\n\
         eq(f_ch(s1, 3, 86), NF, 'f_ch long miss before trailing \\n');\n\
         eq(f_ch(s1, 3, 87), 86, 'f_ch long hit');\n\
         eq(f_ch(s1, 3, s1.length), 86, 'f_ch suffix hit');\n\
         eq(f_ch(s1, 50, 10), NF, 'f_ch start > end');\n\
         eq(r_ch(s1, 4, 20), NF, 'r_ch short miss after leading x');\n\
         eq(r_ch(s1, 0, 4), 3, 'r_ch prefix hit');\n\
         eq(r_ch(s1, 4, 87), NF, 'r_ch long miss before trailing x');\n\
         eq(r_ch(s1, 4, 88), 87, 'r_ch long hit');\n\
         eq(r_ch(s1, 0, 88), 87, 'r_ch full hit');\n\
         const eacute = '\\xc3\\xa9';\n\
         const su = 'a' + eacute + 'b' + eacute + 'c';\n\
         eq(r_ch_z(su, 2), NF, 'r_ch_z straddling end');\n\
         eq(r_ch_z(su, 3), 1, 'r_ch_z first eacute');\n\
         eq(r_ch_z(su, 5), 1, 'r_ch_z straddling second eacute');\n\
         eq(r_ch_z(su, 6), 4, 'r_ch_z second eacute');\n\
         eq(r_ch_z(su, su.length + 1), NF, 'r_ch_z oob end');\n\
         eq(f_str(s1, 1, 85), NF, 'f_str straddling start and end');\n\
         eq(f_str(s1, 1, 86), 84, 'f_str exact end hit');\n\
         eq(f_str(s1, 0, 2), 0, 'f_str start hit');\n\
         eq(r_str(s1, 1, 85), NF, 'r_str straddling start and end');\n\
         eq(r_str(s1, 0, 85), 0, 'r_str prefix hit');\n\
         eq(r_str(s1, 1, 86), 84, 'r_str interior hit');\n\
         eq(f_str1(s1, 4, 20), NF, 'f_str1 short miss');\n\
         eq(f_str1(s1, 3, 20), 3, 'f_str1 short hit');\n\
         eq(f_empty(s1, 0, s1.length), NF, 'f_empty always NF');\n\
         // 2. Dynamic shim helpers match inline behavior\n\
         eq(d_f_ch(su, 2, 5, 0xe9), NF, 'd_f_ch straddling');\n\
         eq(d_f_ch(su, 2, 6, 0xe9), 4, 'd_f_ch non-ascii hit');\n\
         eq(d_r_ch(su, 2, 5, 0xe9), NF, 'd_r_ch straddling');\n\
         eq(d_r_ch(su, 2, 6, 0xe9), 4, 'd_r_ch non-ascii hit');\n\
         eq(d_f_str(s1, 1, 85, 'ab'), NF, 'd_f_str straddling');\n\
         eq(d_f_str(s1, 1, 86, 'ab'), 84, 'd_f_str hit');\n\
         eq(d_f_str(s1, 0, s1.length, ''), NF, 'd_f_str empty');\n\
         eq(d_r_str(s1, 1, 85, 'ab'), NF, 'd_r_str straddling');\n\
         eq(d_r_str(s1, 1, 86, 'ab'), 84, 'd_r_str hit');\n\
         eq(d_r_str(s1, 0, s1.length, ''), NF, 'd_r_str empty');\n\
         // 3. Bounded-scan proof on 1 MiB backing string (unbounded would scan 4+ GiB)\n\
         const huge = 'a'.repeat(1024 * 1024);\n\
         const t0 = Date.now();\n\
         for (let k = 0; k < 2000; k++) {{\n\
           eq(f_ch_z(huge, 16), NF, 'huge f_ch_z short');\n\
           eq(f_ch(huge, 10, 120), NF, 'huge f_ch long');\n\
           eq(f_str(huge, 10, 120), NF, 'huge f_str long');\n\
           eq(r_ch(huge, huge.length - 16, huge.length), NF, 'huge r_ch short');\n\
           eq(r_str(huge, huge.length - 120, huge.length), NF, 'huge r_str long');\n\
           eq(d_f_ch(huge, 10, 120, 10), NF, 'huge d_f_ch');\n\
           eq(d_r_ch(huge, huge.length - 120, huge.length, 10), NF, 'huge d_r_ch');\n\
           eq(d_f_str(huge, 10, 120, 'ab'), NF, 'huge d_f_str');\n\
           eq(d_r_str(huge, huge.length - 120, huge.length, 'ab'), NF, 'huge d_r_str');\n\
         }}\n\
         const elapsed = Date.now() - t0;\n\
         if (elapsed > 5000) throw new Error('unbounded scan detected: ' + elapsed + 'ms');\n\
         console.log('OK');\n"
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}

#[test]
fn phase2c_bstr_slice_search_and_slice_reverse_lowerings() {
    let mut interns = Interns::new();
    let rev_sym = interns.intern_str("core$slice$impl_0$reverse$h0123456789abcdef");
    let spoof_sym = interns.intern_str("user$slice$reverse$h0123456789abcdef");
    let x_key = interns.intern_str("x");

    let unit = TypeId(1);
    let bool_ty = TypeId(2);
    let u8_ty = TypeId(3);
    let u32_ty = TypeId(4);
    let str_ty = TypeId(5);
    let ref_slice_u8_ty = TypeId(8);
    let mut_slice_u32_ty = TypeId(10);
    let struct_ty = TypeId(11);
    let mut_slice_struct_ty = TypeId(13);
    let mut_slice_unit_ty = TypeId(15);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(2, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    let mut str_desc = mk_desc(5, TypeKind::Str, 0, false);
    str_desc.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    interns.types.insert(str_desc);
    let mut ref_str_desc = mk_desc(
        6,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        8,
        false,
    );
    ref_str_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Str);
    interns.types.insert(ref_str_desc);

    let mk_slice_ref = |interns: &mut Interns, sid: u128, rid: u128, elem: TypeId, mut_: bool| {
        let mut sd = mk_desc(sid, TypeKind::Slice(elem), 0, false);
        sd.layout = mires_object::jir::types::LayoutFacts::unknown(false);
        interns.types.insert(sd);
        let mut rd = mk_desc(
            rid,
            TypeKind::Reference {
                pointee: TypeId(sid),
                mutable: mut_,
            },
            8,
            false,
        );
        rd.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        interns.types.insert(rd);
    };
    mk_slice_ref(&mut interns, 7, 8, u8_ty, false);
    mk_slice_ref(&mut interns, 9, 10, u32_ty, true);
    interns.types.insert(mk_desc(
        11,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 5,
                local_hash: 11,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: x_key,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(x_key),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        4,
        true,
    ));
    mk_slice_ref(&mut interns, 12, 13, struct_ty, true);
    mk_slice_ref(&mut interns, 14, 15, unit, true);

    let rev_item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 1,
        },
        instantiation: 1,
    };
    let rev_struct_item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 1,
        },
        instantiation: 2,
    };
    let rev_zst_item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 1,
        },
        instantiation: 3,
    };
    let spoof_item = ItemId {
        definition: DefinitionId {
            crate_id: 99,
            local_hash: 1,
        },
        instantiation: 1,
    };
    let sw_item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 2,
        },
        instantiation: 1,
    };
    let ew_item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 3,
        },
        instantiation: 1,
    };

    let mut ascii = crate::analysis::ascii::AsciiFacts::default();
    ascii.slice_reverse.insert(rev_item);
    ascii.slice_reverse.insert(rev_struct_item);
    ascii.slice_reverse.insert(rev_zst_item);
    ascii.slice_starts_with.insert(sw_item);
    ascii.slice_ends_with.insert(ew_item);

    let heap = HeapPlan::test_unregistered();
    let items = host::ItemIndex::new();
    let bv_clean = ByteViewPlan::ProxyFreeElideScalar;

    // 1. Primitive &mut [u32] reverse -> inline while loop, no call.
    let mk_rev_func =
        |slice_ty: TypeId, callee_item: ItemId, link_name, semantic: CallSemantic| Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 20,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![slice_ty],
                result: unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![ValueDef {
                ty: slice_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            }]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: callee_item,
                            link_name,
                        },
                        args: vec![ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic,
                    },
                }],
                term: RTerm::Return(None),
            }]),
        };

    let rev_sem =
        CallSemantic::Standard(mires_object::jir::semantic::StandardOperation::SliceReverse);
    let js_u32 = lower_func_bstr(
        &interns,
        &mk_rev_func(mut_slice_u32_ty, rev_item, rev_sym, rev_sem.clone()),
        &heap,
        bv_clean,
        &items,
        Some(&ascii),
    );
    assert!(js_u32.contains("while ("), "{js_u32}");
    assert!(!js_u32.contains("core$slice$impl_0$reverse"), "{js_u32}");

    // 2. Indirect untracked &mut [Struct] reverse -> inline while loop.
    let js_struct = lower_func_bstr(
        &interns,
        &mk_rev_func(
            mut_slice_struct_ty,
            rev_struct_item,
            rev_sym,
            rev_sem.clone(),
        ),
        &heap,
        bv_clean,
        &items,
        Some(&ascii),
    );
    assert!(js_struct.contains("while ("), "{js_struct}");
    assert!(
        !js_struct.contains("core$slice$impl_0$reverse"),
        "{js_struct}"
    );

    // 3. Indirect tracked (&mut [Struct] with needs_box_tracking) -> MUST fall back!
    let heap_tracked = heap
        .clone()
        .with_boxed_defs(crate::analysis::heap::TrackedSet::all());
    let js_struct_tracked = lower_func_bstr(
        &interns,
        &mk_rev_func(
            mut_slice_struct_ty,
            rev_struct_item,
            rev_sym,
            rev_sem.clone(),
        ),
        &heap_tracked,
        bv_clean,
        &items,
        Some(&ascii),
    );
    assert!(
        js_struct_tracked.contains("core$slice$impl_0$reverse"),
        "{js_struct_tracked}"
    );

    // 4. raw_byte_derefs == true -> MUST fall back!
    let js_raw_bv = lower_func_bstr(
        &interns,
        &mk_rev_func(mut_slice_u32_ty, rev_item, rev_sym, rev_sem.clone()),
        &heap,
        ByteViewPlan::RawByteDerefs,
        &items,
        Some(&ascii),
    );
    assert!(
        js_raw_bv.contains("core$slice$impl_0$reverse"),
        "{js_raw_bv}"
    );

    // 5. ZST &mut [()] reverse -> elided completely (no while, no call).
    let js_zst = lower_func_bstr(
        &interns,
        &mk_rev_func(mut_slice_unit_ty, rev_zst_item, rev_sym, rev_sem),
        &heap,
        bv_clean,
        &items,
        Some(&ascii),
    );
    assert!(!js_zst.contains("while ("), "{js_zst}");
    assert!(!js_zst.contains("core$slice$impl_0$reverse"), "{js_zst}");

    // 6. Unauthenticated spoof -> MUST call canonical function.
    let js_spoof = lower_func_bstr(
        &interns,
        &mk_rev_func(
            mut_slice_u32_ty,
            spoof_item,
            spoof_sym,
            CallSemantic::Ordinary,
        ),
        &heap,
        bv_clean,
        &items,
        Some(&ascii),
    );
    assert!(js_spoof.contains("user$slice$reverse"), "{js_spoof}");

    // 7. Native ByteStr `core::slice::<impl [u8]>::{starts_with,ends_with}` over ByteViews
    // (FullSlice + VarSlice with const 0/1/multi-byte and dynamic ByteView needles).
    let f_bstr_slice = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 30,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ref_slice_u8_ty, ref_slice_u8_ty],
            result: bool_ty,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            ValueDef {
                ty: ref_slice_u8_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: ref_slice_u8_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: ref_slice_u8_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: ref_slice_u8_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: ref_slice_u8_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                Op {
                    result: Some(ValueId(2)),
                    origin: OriginId(0),
                    kind: OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Slice(vec![
                        ConstTree::Scalar {
                            bits: 96,
                            width: mires_object::jir::types::IntWidth::W8,
                        },
                        ConstTree::Scalar {
                            bits: 96,
                            width: mires_object::jir::types::IntWidth::W8,
                        },
                        ConstTree::Scalar {
                            bits: 96,
                            width: mires_object::jir::types::IntWidth::W8,
                        },
                    ])))),
                },
                Op {
                    result: Some(ValueId(3)),
                    origin: OriginId(0),
                    kind: OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Slice(vec![
                        ConstTree::Scalar {
                            bits: 62,
                            width: mires_object::jir::types::IntWidth::W8,
                        },
                    ])))),
                },
                Op {
                    result: Some(ValueId(4)),
                    origin: OriginId(0),
                    kind: OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Slice(
                        Vec::new(),
                    )))),
                },
            ],
            term: RTerm::Return(None),
        }]),
    };
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
    let mut plan = crate::lower::plan::Plan::default();
    plan.names.insert(ValueId(0), "h".to_owned());
    plan.names.insert(ValueId(1), "n".to_owned());
    let summary = ItemSummary::synthetic_available(JsName::from("test_fn"), None);
    let _plans_1 = crate::lower::WholeProgramPlans {
        byte_views: bv_clean,
        heap: &heap,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = super::super::JsCx::for_test(
        &f_bstr_slice,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_1,
            ascii: Some(ascii.for_item(&JsName::new("test_fn".to_owned()))),
            ..crate::lower::js::TestLowerConfig::default()
        },
    );

    let full_bv = super::super::ByteView::full_slice(None);
    let var_bv = super::super::ByteView::var_slice(None);

    let render_lowered = |l: super::Lowered| match l {
        super::Lowered::Value(mut stmts, expr) => {
            stmts.push(jsast::ret(expr));
            jsast::program_to_string(&stmts)
        }
        _ => panic!("expected Value"),
    };

    // FullSlice + multi-byte const `b"```"` -> `h.startsWith("```")`.
    let js_full_sw = render_lowered(
        cx.lower_bstr_slice_search_views(true, ValueId(0), full_bv, ValueId(2), None)
            .unwrap()
            .unwrap(),
    );
    assert!(js_full_sw.contains("h.startsWith(\"```\")"), "{js_full_sw}");

    // FullSlice + 1-byte const `b">"` ends_with -> `h.charCodeAt(h.length - 1) === 62`.
    let js_full_ew1 = render_lowered(
        cx.lower_bstr_slice_search_views(false, ValueId(0), full_bv, ValueId(3), None)
            .unwrap()
            .unwrap(),
    );
    assert!(
        js_full_ew1.contains("h.charCodeAt(h.length - 1) === 62"),
        "{js_full_ew1}"
    );

    // FullSlice + empty const `b""` -> `true`.
    let js_empty = render_lowered(
        cx.lower_bstr_slice_search_views(true, ValueId(0), full_bv, ValueId(4), None)
            .unwrap()
            .unwrap(),
    );
    assert!(js_empty.contains("return true;"), "{js_empty}");

    // VarSlice + multi-byte const `b"```"` starts_with -> `len >= 3 && buf.startsWith("```", off)`.
    let js_var_sw = render_lowered(
        cx.lower_bstr_slice_search_views(true, ValueId(0), var_bv, ValueId(2), None)
            .unwrap()
            .unwrap(),
    );
    assert!(js_var_sw.contains(">= 3 &&"), "{js_var_sw}");
    assert!(js_var_sw.contains(".startsWith(\"```\","), "{js_var_sw}");

    // VarSlice + multi-byte const `b"```"` ends_with -> `len >= 3 && buf.endsWith("```", off + len)`.
    let js_var_ew = render_lowered(
        cx.lower_bstr_slice_search_views(false, ValueId(0), var_bv, ValueId(2), None)
            .unwrap()
            .unwrap(),
    );
    assert!(js_var_ew.contains(">= 3 &&"), "{js_var_ew}");
    assert!(js_var_ew.contains(".endsWith(\"```\","), "{js_var_ew}");

    // VarSlice + dynamic FullSlice needle -> `len >= n.length && buf.startsWith(n, off)`.
    let js_var_dyn = render_lowered(
        cx.lower_bstr_slice_search_views(true, ValueId(0), var_bv, ValueId(1), Some(full_bv))
            .unwrap()
            .unwrap(),
    );
    assert!(js_var_dyn.contains(">= n.length &&"), "{js_var_dyn}");
    assert!(js_var_dyn.contains(".startsWith(n,"), "{js_var_dyn}");
}

#[test]
fn slice_abi_call_materializes_impure_slice_expr_once() {
    let mut interns = Interns::new();
    let u8_ty = TypeId(1);
    let slice_u8 = TypeId(2);
    let ref_slice_u8 = TypeId(3);
    let u32_ty = TypeId(4);
    let make_sym = interns.intern_str("make_slice");
    let use_sym = interns.intern_str("use_slice");

    interns.types.insert(mk_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        false,
    ));
    let mut slice_desc = mk_desc(2, TypeKind::Slice(u8_ty), 0, true);
    slice_desc.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap());
    interns.types.insert(slice_desc);
    let mut ref_desc = mk_desc(
        3,
        TypeKind::Reference {
            pointee: slice_u8,
            mutable: false,
        },
        8,
        false,
    );
    ref_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(ref_desc);
    interns.types.insert(mk_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));

    let make_item = ItemId {
        definition: DefinitionId {
            crate_id: 9,
            local_hash: 501,
        },
        instantiation: 1,
    };
    let use_item = ItemId {
        definition: DefinitionId {
            crate_id: 9,
            local_hash: 502,
        },
        instantiation: 1,
    };
    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 503,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: Vec::new(),
            result: u32_ty,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            ValueDef {
                ty: ref_slice_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: u32_ty,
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
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: make_item,
                            link_name: make_sym,
                        },
                        semantic: CallSemantic::Ordinary,
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                    },
                },
                Op {
                    result: Some(ValueId(1)),
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: use_item,
                            link_name: use_sym,
                        },
                        semantic: CallSemantic::Ordinary,
                        args: vec![ValueId(0)],
                        track_caller: CallerLocation::None,
                    },
                },
            ],
            term: RTerm::Return(Some(ValueId(1))),
        }]),
    };

    let items = host::ItemIndex::new();
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("test_fn"), None);
    let _plans_2 = crate::lower::WholeProgramPlans {
        items: &items,
        byte_views: ByteViewPlan::ProxyFreeElideScalar,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = super::super::JsCx::for_test(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_2,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    // Force `ValueId(0)` inline by lowering `call_op` directly when `expr_of` would return a call.
    let call_expr = jsast::call(jsast::id("make_slice"), Vec::new());
    let (setup, val) = cx.reread(
        call_expr,
        &[
            mires_jsast::ptr::BUF,
            mires_jsast::ptr::OFF,
            mires_jsast::ptr::LEN,
        ],
    );
    let lowered_args = [
        super::super::ptr::sequenced(setup, mires_jsast::ptr::slot_buf(val.clone())),
        mires_jsast::ptr::slot_off(val.clone()),
        mires_jsast::ptr::slot_len(val),
    ];
    let rendered: String = lowered_args
        .iter()
        .map(jsast::expr_to_string)
        .collect::<Vec<_>>()
        .join(", ");
    assert_eq!(
        rendered.matches("make_slice()").count(),
        1,
        "slice-ABI call must evaluate impure slice expr exactly once: {rendered}"
    );
}

#[test]
fn blk_registered_typed_heap_emits_blk_helpers_and_rejects_unregistered_rc_slice() {
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let u8_ty = TypeId(2);
    let usize_ty = TypeId(3);
    let ptr_u8 = TypeId(4);
    let bool_ty = TypeId(5);
    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    let mut u8_desc = mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        false,
    );
    u8_desc.js.byte_element = true;
    interns.types.insert(u8_desc);
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    let mut ptr_desc = mk_desc(
        4,
        TypeKind::RawPointer {
            pointee: u8_ty,
            mutable: true,
        },
        4,
        false,
    );
    ptr_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(ptr_desc);
    interns.types.insert(mk_desc(5, TypeKind::Bool, 1, false));

    let alloc_sym = interns.intern_str("mires_typed_alloc");
    let rc_slice_sym = interns.intern_str("mires_rc_alloc_slice");
    let mk_hook_fn = |local_hash: u64, semantic: CallSemantic, link_name| Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![usize_ty, bool_ty],
            result: ptr_u8,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            ValueDef {
                ty: usize_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: bool_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: ptr_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![Op {
                result: Some(ValueId(2)),
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: local_hash + 100,
                            },
                            instantiation: 1,
                        },
                        link_name,
                    },
                    semantic,
                    args: vec![ValueId(0), ValueId(1)],
                    track_caller: CallerLocation::None,
                },
            }],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };

    let blk_heap = HeapPlan::default()
        .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::BlkRegistered)
        .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General);
    assert!(blk_heap.has_typed_heap());
    assert!(blk_heap.is_blk_registered_typed_heap());
    assert!(!blk_heap.is_unregistered_typed_heap());

    let js_alloc = lower_func(
        &interns,
        &mk_hook_fn(
            601,
            CallSemantic::Standard(StandardOperation::TypedAlloc),
            alloc_sym,
        ),
        &blk_heap,
    );
    assert!(
        js_alloc.contains("__rt.t_alloc_ta_blk(") && !js_alloc.contains("__rt.t_alloc_ta("),
        "BlkRegistered TypedAlloc must emit t_alloc_ta_blk: {js_alloc}"
    );

    let js_rc = lower_func(
        &interns,
        &mk_hook_fn(
            602,
            CallSemantic::Standard(StandardOperation::RcAllocSlice),
            rc_slice_sym,
        ),
        &blk_heap,
    );
    let _ = unit;
    assert!(
        !js_rc.contains("__rt.t_alloc_ta(") && !js_rc.contains("__rt.t_alloc_arr("),
        "BlkRegistered must decline unregistered RcAllocSlice back to Rust hook: {js_rc}"
    );
}

#[test]
fn dynamic_encode_utf8_and_bstr_char_affix_fast_paths() {
    let mut interns = Interns::new();
    let u8_ty = TypeId(1);
    let char_ty = TypeId(2);
    let bool_ty = TypeId(3);
    let arr4_ty = TypeId(4);
    let slice_u8 = TypeId(5);
    let mut_slice_u8 = TypeId(6);
    let str_ty = TypeId(7);
    let ref_str = TypeId(8);
    let mut_ref_arr4 = TypeId(9);
    let unit_ty = TypeId(10);

    let mut u8_desc = mk_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        false,
    );
    u8_desc.js.byte_element = true;
    interns.types.insert(u8_desc);
    interns.types.insert(mk_desc(2, TypeKind::Char, 4, false));
    interns.types.insert(mk_desc(3, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Array {
            element: u8_ty,
            length: 4,
        },
        4,
        true,
    ));
    let mut slice_desc = mk_desc(5, TypeKind::Slice(u8_ty), 0, true);
    slice_desc.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap());
    interns.types.insert(slice_desc);
    let mut mut_slice_desc = mk_desc(
        6,
        TypeKind::Reference {
            pointee: slice_u8,
            mutable: true,
        },
        8,
        false,
    );
    mut_slice_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(mut_slice_desc);
    let mut str_desc = mk_desc(7, TypeKind::Str, 0, true);
    str_desc.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap());
    interns.types.insert(str_desc);
    let mut ref_str_desc = mk_desc(
        8,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        8,
        false,
    );
    ref_str_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Str);
    interns.types.insert(ref_str_desc);
    let mut mut_arr4_desc = mk_desc(
        9,
        TypeKind::Reference {
            pointee: arr4_ty,
            mutable: true,
        },
        4,
        false,
    );
    mut_arr4_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(mut_arr4_desc);
    interns
        .types
        .insert(mk_desc(10, TypeKind::Tuple(Vec::new()), 0, false));

    let enc_sym = interns.intern_str("core$char$methods$encode_utf8_raw$h1234567890abcdef");
    let from_utf8_sym = interns.intern_str("from_utf8_unchecked");
    let enc_item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 701,
        },
        instantiation: 1,
    };
    let from_utf8_item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 702,
        },
        instantiation: 1,
    };
    let sw_item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 703,
        },
        instantiation: 1,
    };
    let sw_sym = interns.intern_str("str_starts_with");

    let mut items = host::ItemIndex::new();
    items.insert(
        enc_item,
        host::ItemEntry {
            name: "core$char$encode_utf8_raw".to_owned(),
            params: Some(2),
            result: Some(mut_slice_u8),
            arguments: vec![char_ty, mut_slice_u8],
            caller_location: false,
            caller_location_def: None,
            is_core: true,
            is_zst_closure_receiver: false,
            standard: None,
        },
    );
    let _ = from_utf8_item;

    let heap = HeapPlan::default()
        .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
        .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);

    // 1. Dead-scratch dynamic `encode_utf8_raw(c, &mut [0; 4])` -> `from_utf8_unchecked` -> `__rt.bstr_char(c)`
    //    AND `StrStartsWith(s, __rt.bstr_char(c))` -> ASCII `charCodeAt(0) === c` fast path!
    let f_dead_dyn = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 710,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ref_str, char_ty],
            result: bool_ty,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::from(vec![mires_jir_ssa::repr::CellDef {
            ty: arr4_ty,
            boxed: false,
            preserve_identity: false,
            origin: OriginId(0),
        }]),
        values: IndexVec::from(vec![
            ValueDef {
                ty: ref_str,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            }, // v0: s
            ValueDef {
                ty: char_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            }, // v1: c
            ValueDef {
                ty: u8_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            }, // v2: 0u8
            ValueDef {
                ty: arr4_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            }, // v3: [0; 4]
            ValueDef {
                ty: mut_ref_arr4,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            }, // v4: &mut cell
            ValueDef {
                ty: mut_slice_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            }, // v5: &mut [u8]
            ValueDef {
                ty: mut_slice_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            }, // v6: encode_utf8_raw(c, v5)
            ValueDef {
                ty: ref_str,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            }, // v7: transmute(v6) -> &str
            ValueDef {
                ty: bool_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            }, // v8: starts_with(s, v7)
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::CellAlloc(mires_jir_ssa::repr::CellId(0)),
                },
                Op {
                    result: Some(ValueId(2)),
                    origin: OriginId(0),
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: mires_object::jir::types::IntWidth::W8,
                    }),
                },
                Op {
                    result: Some(ValueId(3)),
                    origin: OriginId(0),
                    kind: OpKind::Repeat {
                        v: ValueId(2),
                        count: 4,
                    },
                },
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::CellStore {
                        cell: mires_jir_ssa::repr::CellId(0),
                        v: ValueId(3),
                    },
                },
                Op {
                    result: Some(ValueId(4)),
                    origin: OriginId(0),
                    kind: OpKind::BorrowView {
                        root: mires_jir_ssa::repr::Root::Cell(mires_jir_ssa::repr::CellId(0)),
                        path: Vec::new(),
                        mutable: true,
                    },
                },
                Op {
                    result: Some(ValueId(5)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: mires_object::jir::semantic::CastKind::PointerCoercion,
                        v: ValueId(4),
                        from: mut_ref_arr4,
                        to: mut_slice_u8,
                    },
                },
                Op {
                    result: Some(ValueId(6)),
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: enc_item,
                            link_name: enc_sym,
                        },
                        semantic: CallSemantic::Ordinary,
                        args: vec![ValueId(1), ValueId(5)],
                        track_caller: CallerLocation::None,
                    },
                },
                Op {
                    result: Some(ValueId(7)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: mires_object::jir::semantic::CastKind::Transmute,
                        v: ValueId(6),
                        from: mut_slice_u8,
                        to: ref_str,
                    },
                },
                Op {
                    result: Some(ValueId(8)),
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: sw_item,
                            link_name: sw_sym,
                        },
                        semantic: CallSemantic::Standard(StandardOperation::StrStartsWith),
                        args: vec![ValueId(0), ValueId(7)],
                        track_caller: CallerLocation::None,
                    },
                },
            ],
            term: RTerm::Return(Some(ValueId(8))),
        }]),
    };
    let _ = from_utf8_sym;

    let js_dead = lower_func_bstr(
        &interns,
        &f_dead_dyn,
        &heap,
        ByteViewPlan::ProxyFreeElideScalar,
        &items,
        None,
    );
    assert!(
        !js_dead.contains("encode_utf8_raw") && !js_dead.contains("[0, 0, 0, 0]"),
        "dead-scratch dynamic encode_utf8 must elide scratch array and call:\n{js_dead}"
    );
    assert!(
        js_dead.contains("< 128")
            && js_dead.contains(".charCodeAt(0) ===")
            && js_dead.contains("__rt.bstr_char("),
        "starts_with(bstr_char(c)) must emit ASCII charCodeAt(0) guard:\n{js_dead}"
    );

    // 2. Live-scratch dynamic `encode_utf8_raw(c, &mut buf)` (cell stays live because it is returned):
    //    must inline 1..=4 byte UTF-8 writes without calling `encode_utf8_raw`.
    let mut f_live_dyn = f_dead_dyn.clone();
    f_live_dyn.sig.result = arr4_ty;
    f_live_dyn.values.truncate(7);
    f_live_dyn.values.push(ValueDef {
        ty: arr4_ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    }); // v7: CellLoad(0)
    f_live_dyn.blocks[mires_jir_ssa::repr::RBlockId(0)]
        .plain_ops
        .truncate(7);
    f_live_dyn.blocks[mires_jir_ssa::repr::RBlockId(0)]
        .plain_ops
        .push(Op {
            result: Some(ValueId(7)),
            origin: OriginId(0),
            kind: OpKind::CellLoad(mires_jir_ssa::repr::CellId(0)),
        });
    f_live_dyn.blocks[mires_jir_ssa::repr::RBlockId(0)].term = RTerm::Return(Some(ValueId(7)));
    let js_live = lower_func_bstr(
        &interns,
        &f_live_dyn,
        &heap,
        ByteViewPlan::ProxyFreeElideScalar,
        &items,
        None,
    );
    assert!(
        !js_live.contains("encode_utf8_raw")
            && js_live.contains("< 128")
            && js_live.contains("2048"),
        "live-scratch dynamic encode_utf8 must inline 1..=4 byte UTF-8 writes:\n{js_live}"
    );

    // 3. Live-scratch const `encode_utf8_raw('x', &mut buf)` (`CharSearcher::new` pattern where
    //    the scratch cell stays live after an unmutated `&str` materialization): must STILL fold
    //    the `&str` materialization to `"x"` and inline the byte write!
    let mut f_live_const = f_dead_dyn;
    f_live_const.sig.arguments = vec![ref_str];
    f_live_const.sig.abi.parameters = 1;
    f_live_const.sig.result = arr4_ty;
    f_live_const.blocks[mires_jir_ssa::repr::RBlockId(0)].params = vec![ValueId(0)];
    f_live_const.blocks[mires_jir_ssa::repr::RBlockId(0)]
        .plain_ops
        .insert(
            0,
            Op {
                result: Some(ValueId(1)),
                origin: OriginId(0),
                kind: OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(b'x'),
                    width: mires_object::jir::types::IntWidth::W32,
                }),
            },
        );
    f_live_const.values.push(ValueDef {
        ty: arr4_ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    }); // v9: CellLoad(0)
    f_live_const.blocks[mires_jir_ssa::repr::RBlockId(0)]
        .plain_ops
        .push(Op {
            result: Some(ValueId(9)),
            origin: OriginId(0),
            kind: OpKind::CellLoad(mires_jir_ssa::repr::CellId(0)),
        });
    f_live_const.blocks[mires_jir_ssa::repr::RBlockId(0)].term = RTerm::Return(Some(ValueId(9)));
    let js_live_const = lower_func_bstr(
        &interns,
        &f_live_const,
        &heap,
        ByteViewPlan::ProxyFreeElideScalar,
        &items,
        None,
    );
    assert!(
        !js_live_const.contains("encode_utf8_raw") && !js_live_const.contains("bstr_of"),
        "live-scratch const encode_utf8 must inline write and fold unmutated &str read:\n{js_live_const}"
    );
    let _ = unit_ty;
}

#[test]
fn virtual_call_emits_guarded_pic_in_release_speed_and_plain_dispatch_in_size() {
    use std::collections::BTreeMap;

    use super::super::unsize::{VtablePicEntry, VtablePicIndex, VtablePicMethod};
    use super::Lowered;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        IntFacts, IntWidth, LayoutFacts, PointerForm, TypeDescriptor, TypeKind,
    };

    let base_js = |id: TypeId| JsFacts {
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled: id,
        byte_element: false,
        shape: mires_object::jir::types::JsShape::Plain,
        is_freeze: false,
    };

    let mut interns = Interns::new();
    let t_u32 = TypeId(1);
    let t_dyn = TypeId(2);
    let t_ref_dyn = TypeId(3);
    let principal = DefinitionId {
        crate_id: 7,
        local_hash: 42,
    };
    let align4 = std::num::NonZeroU64::new(4).unwrap();
    interns.types.insert(TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: mires_object::jir::types::JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..base_js(t_u32)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_dyn,
        name: None,
        kind: TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                principal,
            )),
            auto: Vec::new(),
        },
        layout: LayoutFacts::unknown(false),
        js: base_js(t_dyn),
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_dyn,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_dyn,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, align4),
        js: JsFacts {
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::FatDyn),
            ..base_js(t_ref_dyn)
        },
    });

    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: 1,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![t_ref_dyn, t_u32],
            result: t_u32,
            abi: AbiSignature::default(),
        },
        values: IndexVec::from(vec![
            ValueDef {
                ty: t_ref_dyn,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: t_u32,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: t_u32,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![Op {
                result: Some(ValueId(2)),
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 3,
                        receiver: t_dyn,
                    },
                    semantic: CallSemantic::Ordinary,
                    args: vec![ValueId(0), ValueId(1)],
                    track_caller: CallerLocation::None,
                },
            }],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };

    let method_sig = |name: &str| VtablePicMethod {
        name: name.to_owned(),
        param_count: 2,
        arg_tys: vec![t_u32],
        ret_ty: Some(t_u32),
    };
    let mut pics = VtablePicIndex::new();
    pics.insert(
        mires_object::jir::semantic::TraitRefKey::non_generic(principal),
        vec![
            VtablePicEntry {
                vtable: "vt_a".to_owned(),
                methods: BTreeMap::from([(3, method_sig("fn_a"))]),
            },
            VtablePicEntry {
                vtable: "vt_b".to_owned(),
                methods: BTreeMap::from([(3, method_sig("fn_b"))]),
            },
            VtablePicEntry {
                vtable: "vt_c".to_owned(),
                methods: BTreeMap::from([(3, method_sig("fn_a"))]),
            },
        ],
    );

    let summary = ItemSummary::synthetic_available(JsName::from("dispatch"), None);
    let run_profile = |profile: Profile| {
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(profile));
        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let _plans_3 = crate::lower::WholeProgramPlans {
            vtable_pics: &pics,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = super::super::JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_3,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let Lowered::Value(prelude, expr) = cx
            .emit_virtual_call(
                3,
                t_dyn,
                &[ValueId(0), ValueId(1)],
                Some(ValueId(2)),
                vec![jsast::id("r"), jsast::id("x")],
                false,
            )
            .unwrap()
        else {
            panic!("expected value lowering");
        };
        let mut out = String::new();
        for s in &prelude {
            out.push_str(&jsast::stmt_to_string(s));
        }
        out.push_str(&jsast::expr_to_string(&expr));
        out
    };

    let speed_js = run_profile(Profile::ReleaseSpeed);
    assert!(
        speed_js.contains("vt_a")
            && speed_js.contains("vt_c")
            && speed_js.contains("fn_a(")
            && speed_js.contains("vt_b")
            && speed_js.contains("fn_b(")
            && speed_js.contains("[3]("),
        "ReleaseSpeed should emit guarded grouped PIC with fallback: {speed_js}"
    );
    assert_eq!(
        speed_js.matches("fn_a(").count(),
        1,
        "vt_a and vt_c sharing fn_a must coalesce into one direct call arm: {speed_js}"
    );

    let size_js = run_profile(Profile::ReleaseSize);
    assert!(
        !size_js.contains("vt_a") && size_js.contains(".$m[3]("),
        "ReleaseSize must keep compact plain virtual dispatch: {size_js}"
    );
}

#[test]
fn vtable_eq_lowers_to_meta_strict_eq_and_records_vtable_ref() {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeKind};
    use std::num::NonZeroU64;

    let align4 = NonZeroU64::new(4).expect("non-zero");
    let principal = DefinitionId {
        crate_id: 9,
        local_hash: 42,
    };
    let t_bool = TypeId(1);
    let t_dyn = TypeId(2);
    let t_ref_dyn = TypeId(3);

    let mut interns = Interns::default();
    let vt_foo = interns.intern_str("vt_foo");
    let base_js = |id: TypeId| JsFacts {
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled: id,
        byte_element: false,
        shape: mires_object::jir::types::JsShape::Plain,
        is_freeze: false,
    };
    interns.types.insert(TypeDescriptor {
        id: t_bool,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, NonZeroU64::MIN),
        js: base_js(t_bool),
    });
    interns.types.insert(TypeDescriptor {
        id: t_dyn,
        name: None,
        kind: TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                principal,
            )),
            auto: Vec::new(),
        },
        layout: LayoutFacts::unknown(false),
        js: base_js(t_dyn),
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_dyn,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_dyn,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, align4),
        js: JsFacts {
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::FatDyn),
            ..base_js(t_ref_dyn)
        },
    });

    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 1,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![t_ref_dyn],
            result: t_bool,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        values: IndexVec::from(vec![
            ValueDef {
                ty: t_ref_dyn,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: t_bool,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![Op {
                result: Some(ValueId(1)),
                origin: OriginId(0),
                kind: OpKind::VtableEq {
                    fat: ValueId(0),
                    vtable: vt_foo,
                },
            }],
            term: RTerm::Return(Some(ValueId(1))),
        }]),
    };
    let verified = func
        .into_verified::<crate::jir::repr::AnyStage>(&interns.types)
        .expect("VtableEq function verifies");

    let js_name = JsName::from("check_vt");
    let summary = ItemSummary::synthetic_available(js_name.clone(), None);
    let opts = crate::opts::Opts::default();
    let body = Body::Function(FnBody {
        item: verified.item,
        semantic: BodySemantic::Ordinary,
        signature: verified.sig.clone(),
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
    });
    let items_idx = host::ItemIndex::new();
    let vtables_idx = unsize::VtableIndex::new();
    let _plans_3 = crate::lower::WholeProgramPlans {
        items: &items_idx,
        drop_glue: host::EMPTY_DROP_GLUE,
        vtables: &vtables_idx,
        byte_views: ByteViewPlan::ProxyFreeElideScalar,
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
        plans: &_plans_3,
        ascii: None,
    };
    let lowered =
        crate::lower::lower_func_probe(&input, &verified).expect("VtableEq lowers cleanly");
    let js = jsast::stmt_to_string(&lowered.decl);
    assert!(
        js.contains(".$m === vt_foo"),
        "OpKind::VtableEq must lower to `fat.$m === vt_foo`, got: {js}"
    );
    assert!(
        lowered.refs.contains(&JsName::from("vt_foo")),
        "LoweredItem.refs must retain the vtable symbol so tree-shaking never drops it: {:?}",
        lowered.refs
    );
}

#[test]
fn virtual_call_vtable_pic_filters_by_arity_arg_and_return_signature() {
    use std::collections::{BTreeMap, BTreeSet};
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mires_jsast::jsast::Expr;
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemKind, JsName};
    use mires_object::jir::interns::{Interns, StrId};
    use mires_object::jir::origin::{OriginId, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, Body, BodySemantic, DefinitionId, DirectItemRef, FnBody, ItemId,
        Local, LocalId, LocalRole, Signature, SpreadArgument, Terminator, VtableBody, VtableMethod,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeKind,
    };
    use mires_object::opts::Profile;

    use super::Lowered;
    use crate::item::{ItemMap, LinkItem, LinkJir, Linkage};

    let align4 = NonZeroU64::new(4).expect("non-zero");
    let fn_trait = DefinitionId {
        crate_id: 1,
        local_hash: 0xF00D,
    };
    let t_u32 = TypeId(1);
    let t_bool = TypeId(2);
    let t_ref_u32 = TypeId(3);
    let t_tuple_empty = TypeId(4);
    let t_tuple_ref_u32 = TypeId(5);
    let t_dyn_fn = TypeId(6);
    let t_ref_dyn_fn = TypeId(7);

    let mut interns = Interns::default();
    let base_js = |id: TypeId| JsFacts {
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled: id,
        byte_element: false,
        shape: mires_object::jir::types::JsShape::Plain,
        is_freeze: false,
    };
    interns.types.insert(TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: mires_object::jir::types::JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..base_js(t_u32)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_bool,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, NonZeroU64::MIN),
        js: base_js(t_bool),
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_u32,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_u32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, align4),
        js: base_js(t_ref_u32),
    });
    interns.types.insert(TypeDescriptor {
        id: t_tuple_empty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: base_js(t_tuple_empty),
    });
    interns.types.insert(TypeDescriptor {
        id: t_tuple_ref_u32,
        name: None,
        kind: TypeKind::Tuple(vec![t_ref_u32]),
        layout: LayoutFacts::sized(4, align4),
        js: base_js(t_tuple_ref_u32),
    });
    interns.types.insert(TypeDescriptor {
        id: t_dyn_fn,
        name: None,
        kind: TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                fn_trait,
            )),
            auto: Vec::new(),
        },
        layout: LayoutFacts::unknown(false),
        js: base_js(t_dyn_fn),
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_dyn_fn,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_dyn_fn,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, align4),
        js: JsFacts {
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::FatDyn),
            ..base_js(t_ref_dyn_fn)
        },
    });

    // Build 6 live `Fn` vtables under the SAME `core::ops::Fn` principal (exceeding the 4-target
    // cap if unfiltered):
    // - 2 `Fn() -> u32` (0-arg, spread empty tuple)
    // - 1 `Fn() -> bool` (0-arg, mismatched return type)
    // - 3 `Fn(&u32) -> bool` (1-arg, spread 1-tuple `(&u32,)`)
    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let specs: &[(&str, &str, TypeId, u16, TypeId, u64)] = &[
        ("vt_zero_a", "fn_zero_a", t_tuple_empty, 0, t_u32, 1),
        ("vt_zero_b", "fn_zero_b", t_tuple_empty, 0, t_u32, 2),
        ("vt_zero_bool", "fn_zero_bool", t_tuple_empty, 0, t_bool, 3),
        ("vt_one_a", "fn_one_a", t_tuple_ref_u32, 1, t_bool, 4),
        ("vt_one_b", "fn_one_b", t_tuple_ref_u32, 1, t_bool, 5),
        ("vt_one_c", "fn_one_c", t_tuple_ref_u32, 1, t_bool, 6),
    ];
    for &(vt_name, fn_name, tuple_ty, spread_arity, ret_ty, hash) in specs {
        let mut fn_ins = interns.clone();
        let fn_sym = fn_ins.intern_str(fn_name);
        let shared = Arc::new(fn_ins);
        let fn_item_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: hash,
            },
            instantiation: 0,
        };
        let fn_body = Body::Function(FnBody {
            item: fn_item_id,
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![t_ref_u32, tuple_ty],
                result: ret_ty,
                abi: AbiSignature {
                    parameters: 2,
                    spread: Some(SpreadArgument {
                        local: LocalId(2),
                        arity: spread_arity,
                    }),
                    caller_location: false,
                    inline: Default::default(),
                },
            },
            locals: IndexVec::from(vec![
                Local {
                    ty: ret_ty,
                    role: LocalRole::Return,
                },
                Local {
                    ty: t_ref_u32,
                    role: LocalRole::Argument,
                },
                Local {
                    ty: tuple_ty,
                    role: LocalRole::Argument,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                statements: Vec::new(),
                terminator: Terminator::Return,
                cleanup: false,
            }]),
        });
        let fn_js = JsName::from(fn_name);
        table.insert(
            fn_js.clone(),
            LinkItem {
                name: fn_js.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: String::new(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_decoded(
                    ItemSummary::synthetic_available(fn_js, Some(fn_item_id))
                        .with_kind(ItemKind::Fn),
                    fn_body,
                    OriginTable::empty(StrId(0)),
                    Arc::clone(&shared),
                ),
            },
        );
        let vt_body = Body::Vtable(VtableBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 100 + hash,
                },
                instantiation: 0,
            },
            concrete: t_u32,
            trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                fn_trait,
            )),
            drop_in_place: None,
            size: 4,
            align: align4,
            methods: vec![VtableMethod::Method(DirectItemRef {
                item: fn_item_id,
                link_name: fn_sym,
            })],
        });
        let vt_js = JsName::from(vt_name);
        table.insert(
            vt_js.clone(),
            LinkItem {
                name: vt_js.clone(),
                kind: ItemKind::Vtable,
                js: String::new(),
                refs: BTreeSet::from([JsName::from(fn_name)]),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: String::new(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_decoded(
                    ItemSummary::synthetic_available(vt_js, Some(vt_body.item()))
                        .with_kind(ItemKind::Vtable),
                    vt_body,
                    OriginTable::empty(StrId(0)),
                    shared,
                ),
            },
        );
    }

    let live: BTreeSet<JsName> = table.keys().cloned().collect();
    let pics = crate::link::compile::build_vtable_pic_index(&table, &live);
    assert_eq!(
        pics.get(&mires_object::jir::semantic::TraitRefKey::non_generic(
            fn_trait
        ))
        .map(Vec::len),
        Some(6),
        "all 6 live Fn vtables should be indexed under the shared Fn principal"
    );

    let emit_for_site = |arg_tys: &[TypeId], ret_ty: TypeId, arg_exprs: Vec<Expr>| -> String {
        let mut values = Vec::new();
        let mut params = Vec::new();
        for &ty in arg_tys {
            let vid = ValueId(values.len() as u32);
            values.push(ValueDef {
                ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
            params.push(vid);
        }
        let res_id = ValueId(values.len() as u32);
        values.push(ValueDef {
            ty: ret_ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 90,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: arg_tys.to_vec(),
                result: ret_ty,
                abi: AbiSignature::default(),
            },
            values: IndexVec::from(values),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: params.clone(),
                plain_ops: vec![Op {
                    result: Some(res_id),
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Virtual {
                            slot: 3,
                            receiver: t_dyn_fn,
                        },
                        semantic: CallSemantic::Ordinary,
                        args: params.clone(),
                        track_caller: CallerLocation::None,
                    },
                }],
                term: RTerm::Return(Some(res_id)),
            }]),
        };
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let summary = ItemSummary::synthetic_available(JsName::from("dispatch_fn"), None);
        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let _plans_4 = crate::lower::WholeProgramPlans {
            vtable_pics: &pics,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = super::super::JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_4,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let Lowered::Value(prelude, expr) = cx
            .emit_virtual_call(3, t_dyn_fn, &params, Some(res_id), arg_exprs, false)
            .expect("emit_virtual_call succeeds")
        else {
            panic!("expected value lowering");
        };
        let mut out = String::new();
        for s in &prelude {
            out.push_str(&jsast::stmt_to_string(s));
        }
        out.push_str(&jsast::expr_to_string(&expr));
        out
    };

    // 0-arg `Fn() -> u32`: MUST emit ONLY `vt_zero_a` and `vt_zero_b` (excluding all 3 1-arg
    // `Fn(&u32) -> bool` vtables AND the 0-arg `Fn() -> bool` mismatched return type!).
    let zero_arg_js = emit_for_site(&[t_ref_dyn_fn], t_u32, vec![jsast::id("f")]);
    assert!(
        zero_arg_js.contains("vt_zero_a")
            && zero_arg_js.contains("fn_zero_a(")
            && zero_arg_js.contains("vt_zero_b")
            && zero_arg_js.contains("fn_zero_b(")
            && zero_arg_js.contains("[3]("),
        "0-arg Fn() -> u32 call should emit 2-target guarded PIC: {zero_arg_js}"
    );
    for excluded in ["vt_zero_bool", "vt_one_a", "vt_one_b", "vt_one_c"] {
        assert!(
            !zero_arg_js.contains(excluded),
            "0-arg Fn() -> u32 PIC must exclude {excluded}: {zero_arg_js}"
        );
    }

    // 1-arg `Fn(&u32) -> bool`: MUST emit ONLY the 3 1-arg vtables!
    let one_arg_js = emit_for_site(
        &[t_ref_dyn_fn, t_ref_u32],
        t_bool,
        vec![jsast::id("f"), jsast::id("x")],
    );
    assert!(
        one_arg_js.contains("vt_one_a")
            && one_arg_js.contains("vt_one_b")
            && one_arg_js.contains("vt_one_c")
            && one_arg_js.contains("fn_one_a(")
            && one_arg_js.contains("fn_one_b(")
            && one_arg_js.contains("fn_one_c("),
        "1-arg Fn(&u32) -> bool call should emit 3-target guarded PIC: {one_arg_js}"
    );
    for excluded in ["vt_zero_a", "vt_zero_b", "vt_zero_bool"] {
        assert!(
            !one_arg_js.contains(excluded),
            "1-arg Fn(&u32) -> bool PIC must exclude {excluded}: {one_arg_js}"
        );
    }
}

#[test]
fn known_none_option_drop_elision_and_fail_closed() {
    use super::Lowered;
    use mires_jir_ssa::repr::{CellDef, CellId, RBlockId, Root};
    use mires_object::jir::semantic::{DirectItemRef, DropGlue};
    use mires_object::jir::types::{EnumTagLayout, IntWidth, TransparentField};

    #[derive(Clone, Copy)]
    enum Case {
        BareValueNone,
        BareValueSome,
        BareCellNone,
        BareCellEscaped,
        TransparentGuardNone,
    }

    let run = |case: Case| -> String {
        let mut interns = Interns::new();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_guard = interns.intern_str("Guard");
        let s_drop = interns.intern_str("drop_opt");

        let t_u32 = TypeId(1);
        let t_unit = TypeId(2);
        let t_opt = TypeId(3);
        let t_guard = TypeId(4);
        let t_ref_opt = TypeId(5);

        interns.types.insert(mk_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns
            .types
            .insert(mk_desc(2, TypeKind::Tuple(Vec::new()), 0, false));
        let opt_desc = mk_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: vec![t_u32],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: mires_object::index_vec::IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: mires_object::index_vec::IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: t_u32,
                                    offset: 4,
                                },
                            ]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta {
                        boundary_kind: mires_object::jir::types::EnumBoundaryKind::Option,
                        ..mires_object::jir::types::EnumMeta::default()
                    },
                },
            },
            8,
            true,
        );
        interns.types.insert(opt_desc);

        // Transparent RAII guard `struct Guard(Option<u32>)` whose `peeled(Guard) == Option<u32>`
        // must NEVER have its direct drop elided when inner `Option` is `None`.
        let mut guard_desc = mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_guard,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: t_opt,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            8,
            true,
        );
        guard_desc.js.peeled = t_opt;
        guard_desc.js.transparent = Some(TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: t_opt,
        });
        interns.types.insert(guard_desc);

        interns.types.insert(mk_desc(
            5,
            TypeKind::Reference {
                mutable: true,
                pointee: t_opt,
            },
            4,
            false,
        ));

        let drop_target = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 99,
                },
                instantiation: 1,
            },
            link_name: s_drop,
        };

        let mut values = Vec::new();
        let mut cells = Vec::new();
        let mut ops = Vec::new();
        match case {
            Case::BareValueNone => {
                values.push(ValueDef {
                    ty: t_opt,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                });
                ops.push(Op {
                    result: Some(ValueId(0)),
                    origin: OriginId(0),
                    kind: OpKind::Aggregate {
                        ty: t_opt,
                        variant: 0,
                        active_field: None,
                        fields: Vec::new(),
                    },
                });
                ops.push(Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Drop {
                        root: Root::Value(ValueId(0)),
                        path: Vec::new(),
                        glue: DropGlue::Direct(drop_target),
                    },
                });
            }
            Case::BareValueSome => {
                values.push(ValueDef {
                    ty: t_u32,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                });
                values.push(ValueDef {
                    ty: t_opt,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                });
                ops.push(Op {
                    result: Some(ValueId(0)),
                    origin: OriginId(0),
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: 7,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                });
                ops.push(Op {
                    result: Some(ValueId(1)),
                    origin: OriginId(0),
                    kind: OpKind::Aggregate {
                        ty: t_opt,
                        variant: 1,
                        active_field: None,
                        fields: vec![ValueId(0)],
                    },
                });
                ops.push(Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Drop {
                        root: Root::Value(ValueId(1)),
                        path: Vec::new(),
                        glue: DropGlue::Direct(drop_target),
                    },
                });
            }
            Case::BareCellNone | Case::BareCellEscaped => {
                cells.push(CellDef {
                    ty: t_opt,
                    boxed: true,
                    preserve_identity: false,
                    origin: OriginId(0),
                });
                values.push(ValueDef {
                    ty: t_opt,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                });
                ops.push(Op {
                    result: Some(ValueId(0)),
                    origin: OriginId(0),
                    kind: OpKind::Aggregate {
                        ty: t_opt,
                        variant: 0,
                        active_field: None,
                        fields: Vec::new(),
                    },
                });
                ops.push(Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::CellStore {
                        cell: CellId(0),
                        v: ValueId(0),
                    },
                });
                if matches!(case, Case::BareCellEscaped) {
                    values.push(ValueDef {
                        ty: t_ref_opt,
                        origin: OriginId(0),
                        carrier: Carrier::Baseline,
                    });
                    ops.push(Op {
                        result: Some(ValueId(1)),
                        origin: OriginId(0),
                        kind: OpKind::BorrowView {
                            root: Root::Cell(CellId(0)),
                            path: Vec::new(),
                            mutable: true,
                        },
                    });
                }
                ops.push(Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Drop {
                        root: Root::Cell(CellId(0)),
                        path: Vec::new(),
                        glue: DropGlue::Direct(drop_target),
                    },
                });
            }
            Case::TransparentGuardNone => {
                values.push(ValueDef {
                    ty: t_opt,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                });
                values.push(ValueDef {
                    ty: t_guard,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                });
                ops.push(Op {
                    result: Some(ValueId(0)),
                    origin: OriginId(0),
                    kind: OpKind::Aggregate {
                        ty: t_opt,
                        variant: 0,
                        active_field: None,
                        fields: Vec::new(),
                    },
                });
                ops.push(Op {
                    result: Some(ValueId(1)),
                    origin: OriginId(0),
                    kind: OpKind::Aggregate {
                        ty: t_guard,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(0)],
                    },
                });
                ops.push(Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Drop {
                        root: Root::Value(ValueId(1)),
                        path: Vec::new(),
                        glue: DropGlue::Direct(drop_target),
                    },
                });
            }
        }

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 20,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: t_unit,
                abi: AbiSignature::default(),
            },
            values: IndexVec::from(values),
            cells: IndexVec::from(cells),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: ops,
                term: RTerm::Return(None),
            }]),
        };

        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let summary = ItemSummary::synthetic_available(JsName::from("drop_test"), None);
        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let mut cx = super::super::JsCx::new(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            None,
        );
        let drop_idx = func.blocks[RBlockId(0)].plain_ops.len() - 1;
        cx.state.cur_op_loc = Some((RBlockId(0), drop_idx as u32));
        let drop_op = &func.blocks[RBlockId(0)].plain_ops[drop_idx];
        let OpKind::Drop { root, path, glue } = &drop_op.kind else {
            unreachable!();
        };
        let Lowered::Done(stmts) = cx.lower_drop(root, path, *glue).expect("lower_drop ok") else {
            panic!("expected Lowered::Done");
        };
        stmts
            .iter()
            .map(jsast::stmt_to_string)
            .collect::<Vec<_>>()
            .join("")
    };

    assert!(
        !run(Case::BareValueNone).contains("drop_opt"),
        "known Option::None SSA value drop must be elided"
    );
    assert!(
        !run(Case::BareCellNone).contains("drop_opt"),
        "known Option::None non-escaping Cell drop must be elided"
    );
    assert!(
        run(Case::BareValueSome).contains("drop_opt"),
        "Option::Some drop MUST NOT be elided"
    );
    assert!(
        run(Case::BareCellEscaped).contains("drop_opt"),
        "escaped Cell holding Option::None MUST NOT have drop elided"
    );
    assert!(
        run(Case::TransparentGuardNone).contains("drop_opt"),
        "transparent wrapper Guard(Option::None) MUST NOT have drop elided"
    );
}

mod native_rc_tests {
    use std::collections::BTreeMap;
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{
        Carrier, Func, Op, OpKind, RBlock, RCallee, RTerm, Root, ValueDef, ValueId,
    };
    use mires_jsast::jsast;
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::interns::{Interns, StrId};
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, CallSemantic, DefinitionId, DirectItemRef, DropGlue,
        FnBody, ItemId, Signature, StandardOperation, VtableBody,
    };
    use mires_object::jir::types::{
        AdtKind, DropKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx,
        FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
        PinnedBoundary, PointerForm, SpecializedEnumRepr, StructCandidate, StructMeta,
        TransparentField, TypeDescriptor, TypeId, TypeKind, VariantDescriptor, VariantIdx,
        WireEnumRepr,
    };

    use crate::analysis::byte_views::ByteViewPlan;
    use crate::analysis::heap::HeapPlan;
    use crate::lower::js::host::{DropGlueIndex, ItemEntry, ItemIndex};
    use crate::lower::js::unsize::VtableIndex;
    use crate::lower::{
        CommittedReprBundle, LowerInput, LoweringPhase, StrWireRepr, WholeProgramPlans,
    };
    use crate::opts::{OptimizerConfig, Opts, Profile};
    use crate::plan::rc_cell::{RcCellInlineOp, RcPayloadKind};

    struct RcTestWorld {
        interns: Interns,
        next_tid: u128,
        s_ptr: StrId,
        s_alloc: StrId,
        s_strong: StrId,
        s_weak: StrId,
        s_value: StrId,
        s_hook: StrId,
        s_none: StrId,
        s_some: StrId,
        s_ok: StrId,
        s_err: StrId,
        unit: TypeId,
        bool_ty: TypeId,
        u8_ty: TypeId,
        u32_ty: TypeId,
        str_ty: TypeId,
        global_ty: TypeId,
        string_ty: TypeId,
        drop_obj: TypeId,
        copy_pt: TypeId,
        slice_u8: TypeId,
        slice_copy_pt: TypeId,
        slice_drop_obj: TypeId,
        dyn_trait: TypeId,
        dyn_principal: DefinitionId,
    }

    struct LowerTestEnv<'a> {
        heap: &'a HeapPlan,
        drop_glue: &'a DropGlueIndex,
        items: &'a ItemIndex,
        repr: CommittedReprBundle<'a>,
        track_unwind: bool,
        str_repr: StrWireRepr,
    }

    impl RcTestWorld {
        fn new() -> Self {
            let mut interns = Interns::new();
            let s_ptr = interns.intern_str("ptr");
            let s_alloc = interns.intern_str("alloc");
            let s_strong = interns.intern_str("strong");
            let s_weak = interns.intern_str("weak");
            let s_value = interns.intern_str("value");
            let s_hook = interns.intern_str("native_rc_hook");
            let s_none = interns.intern_str("None");
            let s_some = interns.intern_str("Some");
            let s_ok = interns.intern_str("Ok");
            let s_err = interns.intern_str("Err");

            let mut w = Self {
                interns,
                next_tid: 1,
                s_ptr,
                s_alloc,
                s_strong,
                s_weak,
                s_value,
                s_hook,
                s_none,
                s_some,
                s_ok,
                s_err,
                unit: TypeId(0),
                bool_ty: TypeId(0),
                u8_ty: TypeId(0),
                u32_ty: TypeId(0),
                str_ty: TypeId(0),
                global_ty: TypeId(0),
                string_ty: TypeId(0),
                drop_obj: TypeId(0),
                copy_pt: TypeId(0),
                slice_u8: TypeId(0),
                slice_copy_pt: TypeId(0),
                slice_drop_obj: TypeId(0),
                dyn_trait: TypeId(0),
                dyn_principal: DefinitionId {
                    crate_id: 7,
                    local_hash: 777,
                },
            };

            w.unit = w.insert_plain(TypeKind::Tuple(Vec::new()), LayoutFacts::zst(), false, None);
            w.bool_ty = w.insert_plain(
                TypeKind::Bool,
                LayoutFacts::sized(1, NonZeroU64::MIN),
                false,
                None,
            );
            w.u8_ty = w.insert_int(IntWidth::W8, false, 1, true);
            w.u32_ty = w.insert_int(IntWidth::W32, false, 4, false);
            w.str_ty = w.insert_plain(
                TypeKind::Str,
                LayoutFacts::unsized_layout(0, NonZeroU64::MIN),
                false,
                None,
            );
            let s_global = w.interns.intern_str("Global");
            let s_global_path = w.interns.intern_str("alloc::alloc::Global");
            w.global_ty = w.insert_struct(
                DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                s_global,
                Some(s_global_path),
                Vec::new(),
                Vec::new(),
                LayoutFacts::zst(),
                false,
                StructMeta::default(),
            );
            let s_string = w.interns.intern_str("String");
            let str_meta = StructMeta {
                candidate: StructCandidate::String,
                ..StructMeta::default()
            };
            w.string_ty = w.insert_struct(
                DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                s_string,
                None,
                Vec::new(),
                Vec::new(),
                LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Structural),
                true,
                str_meta,
            );
            let s_drop_obj = w.interns.intern_str("DropObj");
            let s_id = w.interns.intern_str("id");
            w.drop_obj = w.insert_struct(
                DefinitionId {
                    crate_id: 5,
                    local_hash: 10,
                },
                s_drop_obj,
                None,
                Vec::new(),
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_id),
                    ty: w.u32_ty,
                    offset: 0,
                }],
                LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Own),
                true,
                StructMeta::default(),
            );
            let s_copy_pt = w.interns.intern_str("CopyPt");
            let s_x = w.interns.intern_str("x");
            let s_y = w.interns.intern_str("y");
            w.copy_pt = w.insert_struct(
                DefinitionId {
                    crate_id: 5,
                    local_hash: 11,
                },
                s_copy_pt,
                None,
                Vec::new(),
                vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_x),
                        ty: w.u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_y),
                        ty: w.u32_ty,
                        offset: 4,
                    },
                ],
                LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
                true,
                StructMeta::default(),
            );
            w.slice_u8 = w.insert_plain(
                TypeKind::Slice(w.u8_ty),
                LayoutFacts::unsized_layout(0, NonZeroU64::MIN),
                false,
                None,
            );
            w.slice_copy_pt = w.insert_plain(
                TypeKind::Slice(w.copy_pt),
                LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap()),
                false,
                None,
            );
            w.slice_drop_obj = w.insert_plain(
                TypeKind::Slice(w.drop_obj),
                LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap())
                    .with_drop(DropKind::Structural),
                false,
                None,
            );
            w.dyn_trait = w.insert_plain(
                TypeKind::Dynamic {
                    principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                        w.dyn_principal,
                    )),
                    auto: Vec::new(),
                },
                LayoutFacts::unsized_layout(0, NonZeroU64::MIN).with_drop(DropKind::Own),
                false,
                None,
            );
            w
        }

        fn alloc_tid(&mut self) -> TypeId {
            let tid = TypeId(self.next_tid);
            self.next_tid += 1;
            tid
        }

        fn insert_plain(
            &mut self,
            kind: TypeKind,
            layout: LayoutFacts,
            is_indirect: bool,
            name: Option<StrId>,
        ) -> TypeId {
            let id = self.alloc_tid();
            let mut js = JsFacts::plain(id);
            js.is_indirect = is_indirect;
            js.needs_clone = is_indirect;
            self.interns.types.insert(TypeDescriptor {
                id,
                name,
                kind,
                layout,
                js,
            });
            id
        }

        fn insert_int(
            &mut self,
            width: IntWidth,
            signed: bool,
            size: u64,
            byte_element: bool,
        ) -> TypeId {
            let id = self.alloc_tid();
            let mut js = JsFacts::plain(id);
            js.byte_element = byte_element;
            js.shape = JsShape::Int(IntFacts { signed, width });
            self.interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Integer { signed, width },
                layout: LayoutFacts::sized(size, NonZeroU64::new(size).unwrap()),
                js,
            });
            id
        }

        #[expect(
            clippy::too_many_arguments,
            reason = "test fixture builder for nominal struct TypeDescriptor"
        )]
        fn insert_struct(
            &mut self,
            def: DefinitionId,
            name: StrId,
            path: Option<StrId>,
            args: Vec<TypeId>,
            fields: Vec<FieldDescriptor>,
            layout: LayoutFacts,
            is_indirect: bool,
            meta: StructMeta,
        ) -> TypeId {
            let id = self.alloc_tid();
            let mut js = JsFacts::plain(id);
            js.is_indirect = is_indirect;
            js.needs_clone = is_indirect;
            self.interns.types.insert(TypeDescriptor {
                id,
                name: path,
                kind: TypeKind::Adt {
                    def,
                    args,
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: IndexVec::from(fields),
                        meta,
                    },
                },
                layout,
                js,
            });
            id
        }

        fn mk_ref(&mut self, pointee: TypeId, mutable: bool) -> TypeId {
            let id = self.alloc_tid();
            let p_desc = self.interns.types.get(pointee).expect("pointee exists");
            let (form, size) = if !p_desc.layout.is_sized() {
                match p_desc.kind {
                    TypeKind::Str if !mutable => (PointerForm::Str, 8),
                    TypeKind::Str | TypeKind::Slice(_) => (PointerForm::FatSlice, 8),
                    TypeKind::Dynamic { .. } => (PointerForm::FatDyn, 8),
                    _ => (PointerForm::FatDyn, 8),
                }
            } else if self.interns.types.is_indirect(pointee) {
                (PointerForm::Thin, 4)
            } else {
                (PointerForm::Slot, 4)
            };
            let mut js = JsFacts::plain(id);
            js.shape = JsShape::Pointer(form);
            self.interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(size, NonZeroU64::new(4).unwrap()),
                js,
            });
            id
        }

        fn mk_raw_ptr(&mut self, pointee: TypeId, mutable: bool) -> TypeId {
            let id = self.alloc_tid();
            let p_desc = self.interns.types.get(pointee).expect("pointee exists");
            let (form, size) = if !p_desc.layout.is_sized() {
                match p_desc.kind {
                    TypeKind::Str | TypeKind::Slice(_) => (PointerForm::FatSlice, 8),
                    _ => (PointerForm::FatDyn, 8),
                }
            } else if self.interns.types.is_indirect(pointee) {
                (PointerForm::Thin, 4)
            } else {
                (PointerForm::Slot, 4)
            };
            let mut js = JsFacts::plain(id);
            js.shape = JsShape::Pointer(form);
            self.interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::RawPointer { pointee, mutable },
                layout: LayoutFacts::sized(size, NonZeroU64::new(4).unwrap()),
                js,
            });
            id
        }

        fn mk_rc_inner(&mut self, pointee: TypeId) -> TypeId {
            let s_inner = self.interns.intern_str("RcInner");
            let s_path = self.interns.intern_str("alloc::rc::RcInner");
            let sized = self
                .interns
                .types
                .get(pointee)
                .is_some_and(|d| d.layout.is_sized());
            let layout = if sized {
                LayoutFacts::sized(12, NonZeroU64::new(4).unwrap())
            } else {
                LayoutFacts::unsized_layout(8, NonZeroU64::new(4).unwrap())
            };
            let fields = vec![
                FieldDescriptor {
                    key: FieldKey::Name(self.s_strong),
                    ty: self.u32_ty,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(self.s_weak),
                    ty: self.u32_ty,
                    offset: 4,
                },
                FieldDescriptor {
                    key: FieldKey::Name(self.s_value),
                    ty: pointee,
                    offset: 8,
                },
            ];
            let id = self.alloc_tid();
            let mut js = JsFacts::plain(id);
            js.is_indirect = true;
            js.needs_clone = true;
            self.interns.types.insert(TypeDescriptor {
                id,
                name: Some(s_path),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 50,
                    },
                    args: vec![pointee],
                    abi: NominalAbi::C,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_inner,
                        fields: IndexVec::from(fields),
                        meta: StructMeta::default(),
                    },
                },
                layout,
                js,
            });
            id
        }

        fn mk_rc_pair(&mut self, pointee: TypeId, is_arc: bool) -> (TypeId, TypeId) {
            let inner = self.mk_rc_inner(pointee);
            let inner_ptr = self.mk_raw_ptr(inner, false);
            let sized = self
                .interns
                .types
                .get(pointee)
                .is_some_and(|d| d.layout.is_sized());
            let size = if sized { 4 } else { 8 };

            let s_rc = self.interns.intern_str(if is_arc { "Arc" } else { "Rc" });
            let s_rc_path = self.interns.intern_str(if is_arc {
                "alloc::sync::Arc"
            } else {
                "alloc::rc::Rc"
            });
            let rc_meta = StructMeta {
                candidate: if is_arc {
                    StructCandidate::Arc(HeapAllocator::Global)
                } else {
                    StructCandidate::Rc(HeapAllocator::Global)
                },
                ..StructMeta::default()
            };
            let rc_ty = self.alloc_tid();
            let mut rc_js = JsFacts::plain(rc_ty);
            rc_js.peeled = inner_ptr;
            rc_js.transparent = Some(TransparentField {
                field: FieldIdx(0),
                ty: inner_ptr,
            });
            self.interns.types.insert(TypeDescriptor {
                id: rc_ty,
                name: Some(s_rc_path),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: if is_arc { 61 } else { 60 },
                    },
                    args: vec![pointee, self.global_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_rc,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(self.s_ptr),
                                ty: inner_ptr,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(self.s_alloc),
                                ty: self.global_ty,
                                offset: size,
                            },
                        ]),
                        meta: rc_meta,
                    },
                },
                layout: LayoutFacts::sized(size, NonZeroU64::new(4).unwrap())
                    .with_drop(DropKind::Own),
                js: rc_js,
            });

            let s_weak_name = self.interns.intern_str("Weak");
            let s_weak_path = self.interns.intern_str(if is_arc {
                "alloc::sync::Weak"
            } else {
                "alloc::rc::Weak"
            });
            let weak_ty = self.alloc_tid();
            let mut weak_js = JsFacts::plain(weak_ty);
            weak_js.peeled = inner_ptr;
            weak_js.transparent = Some(TransparentField {
                field: FieldIdx(0),
                ty: inner_ptr,
            });
            self.interns.types.insert(TypeDescriptor {
                id: weak_ty,
                name: Some(s_weak_path),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: if is_arc { 71 } else { 70 },
                    },
                    args: vec![pointee, self.global_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_weak_name,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(self.s_ptr),
                                ty: inner_ptr,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(self.s_alloc),
                                ty: self.global_ty,
                                offset: size,
                            },
                        ]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(size, NonZeroU64::new(4).unwrap())
                    .with_drop(DropKind::Own),
                js: weak_js,
            });
            (rc_ty, weak_ty)
        }

        fn mk_vec(&mut self, elem: TypeId) -> TypeId {
            let s_vec = self.interns.intern_str("Vec");
            let meta = StructMeta {
                candidate: StructCandidate::Vec(HeapAllocator::Global),
                ..StructMeta::default()
            };
            let needs_drop = self
                .interns
                .types
                .get(elem)
                .is_some_and(|d| d.layout.needs_drop());
            let mut layout = LayoutFacts::sized(12, NonZeroU64::new(4).unwrap());
            if needs_drop {
                layout = layout.with_drop(DropKind::Own);
            }
            self.insert_struct(
                DefinitionId {
                    crate_id: 2,
                    local_hash: 80,
                },
                s_vec,
                None,
                vec![elem, self.global_ty],
                Vec::new(),
                layout,
                true,
                meta,
            )
        }

        fn mk_option_null_niche(&mut self, inner: TypeId) -> TypeId {
            let id = self.alloc_tid();
            let mut js = JsFacts::plain(id);
            js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            let inner_needs_drop = self
                .interns
                .types
                .get(inner)
                .is_some_and(|d| d.layout.needs_drop());
            let mut layout = LayoutFacts::sized(4, NonZeroU64::new(4).unwrap());
            if inner_needs_drop {
                layout = layout.with_drop(DropKind::Structural);
            }
            self.interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 90,
                    },
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: self.s_none,
                                logical_discr: 0,
                                fields: IndexVec::new(),
                            },
                            VariantDescriptor {
                                name: self.s_some,
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: inner,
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
                layout,
                js,
            });
            self.interns.types.set_specialized_enum_repr(
                id,
                SpecializedEnumRepr::NullNiche {
                    none_variant: VariantIdx(0),
                    some_variant: VariantIdx(1),
                },
            );
            id
        }

        fn mk_result_int_tag(&mut self, ok_ty: TypeId, err_ty: TypeId) -> TypeId {
            let id = self.alloc_tid();
            let mut js = JsFacts::plain(id);
            js.is_indirect = true;
            js.needs_clone = true;
            js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            self.interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 91,
                    },
                    args: vec![ok_ty, err_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: self.s_ok,
                                logical_discr: 0,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: ok_ty,
                                    offset: 4,
                                }]),
                            },
                            VariantDescriptor {
                                name: self.s_err,
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: err_ty,
                                    offset: 4,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: Some(VariantIdx(0)),
                        tag_key: None,
                        meta: EnumMeta {
                            boundary_kind: EnumBoundaryKind::Result,
                            ..EnumMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
                js,
            });
            self.interns
                .types
                .set_specialized_enum_repr(id, SpecializedEnumRepr::IntTag { fieldless: false });
            id
        }

        fn lower_std_op(
            &self,
            fn_name: &str,
            op_sem: StandardOperation,
            arg_tys: Vec<TypeId>,
            ret_ty: TypeId,
            env: &LowerTestEnv<'_>,
        ) -> String {
            let mut values = Vec::new();
            let mut params = Vec::new();
            for &ty in &arg_tys {
                let vid = ValueId(values.len() as u32);
                values.push(ValueDef {
                    ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                });
                params.push(vid);
            }
            let is_unit = self.interns.types.is_zst(ret_ty);
            let res_v = if is_unit {
                None
            } else {
                let vid = ValueId(values.len() as u32);
                values.push(ValueDef {
                    ty: ret_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                });
                Some(vid)
            };
            let call_op = Op {
                result: res_v,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 999,
                            },
                            instantiation: 0,
                        },
                        link_name: self.s_hook,
                    },
                    args: params.clone(),
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Standard(op_sem),
                },
            };
            let sig = Signature {
                arguments: arg_tys.clone(),
                result: ret_ty,
                abi: AbiSignature {
                    parameters: arg_tys.len() as u16,
                    ..AbiSignature::default()
                },
            };
            let func = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                sig: sig.clone(),
                values: IndexVec::from(values),
                cells: IndexVec::new(),
                blocks: IndexVec::from(vec![RBlock {
                    params,
                    plain_ops: vec![call_op],
                    term: RTerm::Return(res_v),
                }]),
            };
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: sig,
            });
            self.lower_body_with_plans(fn_name, &body, &func, env)
        }

        fn lower_body_with_plans(
            &self,
            fn_name: &str,
            body: &Body,
            func: &Func,
            env: &LowerTestEnv<'_>,
        ) -> String {
            let summary = ItemSummary::synthetic_available(JsName::from(fn_name), None);
            let js_name = JsName::new(fn_name.to_owned());
            let opts = Opts::default()
                .with_optimizer(OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed));
            let vtables = VtableIndex::new();
            let plans = WholeProgramPlans {
                items: env.items,
                drop_glue: env.drop_glue,
                vtables: &vtables,
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                heap: env.heap,
                repr: env.repr,
                track_panic_unwind: env.track_unwind,
                ..WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(body),
                origins: None,
                interns: &self.interns,
                table: &self.interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: env.str_repr,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid test func");
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        }
    }

    fn assert_es2018_clean(js: &str) {
        assert!(!js.contains("??="), "forbidden ES2021 ??= in:\n{js}");
        assert!(!js.contains("?."), "forbidden ES2020 ?. in:\n{js}");
        assert!(!js.contains("1n"), "forbidden BigInt literal in:\n{js}");
    }

    #[test]
    fn native_rc_sized_weak_cyclic_raw_and_ptr_eq_execute_in_node() {
        use StandardOperation as SO;
        let mut w = RcTestWorld::new();
        let (rc_u32, wk_u32) = w.mk_rc_pair(w.u32_ty, false);
        let (rc_obj, wk_obj) = w.mk_rc_pair(w.drop_obj, true);
        let (rc_zst, _wk_zst) = w.mk_rc_pair(w.unit, false);

        let ref_rc_u32 = w.mk_ref(rc_u32, false);
        let mut_rc_u32 = w.mk_ref(rc_u32, true);
        let ref_wk_u32 = w.mk_ref(wk_u32, false);
        let mut_wk_u32 = w.mk_ref(wk_u32, true);
        let ref_u32 = w.mk_ref(w.u32_ty, false);
        let mut_u32 = w.mk_ref(w.u32_ty, true);
        let ptr_u32 = w.mk_raw_ptr(w.u32_ty, false);
        let opt_rc_u32 = w.mk_option_null_niche(rc_u32);
        let res_u32 = w.mk_result_int_tag(w.u32_ty, rc_u32);

        let ref_rc_obj = w.mk_ref(rc_obj, false);
        let mut_rc_obj = w.mk_ref(rc_obj, true);
        let ref_wk_obj = w.mk_ref(wk_obj, false);
        let mut_wk_obj = w.mk_ref(wk_obj, true);
        let ref_obj = w.mk_ref(w.drop_obj, false);
        let ptr_obj = w.mk_raw_ptr(w.drop_obj, false);
        let opt_rc_obj = w.mk_option_null_niche(rc_obj);
        let res_obj = w.mk_result_int_tag(w.drop_obj, rc_obj);

        let ref_rc_zst = w.mk_ref(rc_zst, false);
        let ref_zst = w.mk_ref(w.unit, false);

        let heap = HeapPlan::test_unregistered().with_native_rc(true);
        let mut dg = DropGlueIndex::new();
        dg.insert(w.drop_obj, "drop_obj_glue".to_owned());

        let mut js = String::new();
        let ops: Vec<(&str, SO, Vec<TypeId>, TypeId, bool)> = vec![
            ("rc_u32_new", SO::NativeRcNew, vec![w.u32_ty], rc_u32, false),
            (
                "rc_u32_clone",
                SO::NativeRcClone,
                vec![ref_rc_u32],
                rc_u32,
                false,
            ),
            (
                "rc_u32_deref",
                SO::NativeRcDeref,
                vec![ref_rc_u32],
                ref_u32,
                false,
            ),
            (
                "rc_u32_get_mut_unchk",
                SO::NativeRcGetMutUnchecked,
                vec![mut_rc_u32],
                mut_u32,
                false,
            ),
            (
                "rc_u32_drop",
                SO::NativeRcDrop,
                vec![mut_rc_u32],
                w.unit,
                false,
            ),
            (
                "rc_u32_strong",
                SO::NativeRcStrongCount,
                vec![ref_rc_u32],
                w.u32_ty,
                false,
            ),
            (
                "rc_u32_weak",
                SO::NativeRcWeakCount,
                vec![ref_rc_u32],
                w.u32_ty,
                false,
            ),
            (
                "rc_u32_is_unique",
                SO::NativeRcIsUnique,
                vec![ref_rc_u32],
                w.bool_ty,
                false,
            ),
            (
                "rc_u32_downgrade",
                SO::NativeRcDowngrade,
                vec![ref_rc_u32],
                wk_u32,
                false,
            ),
            (
                "rc_u32_detach_weak",
                SO::NativeRcDetachWeak,
                vec![mut_rc_u32],
                w.unit,
                false,
            ),
            (
                "rc_u32_try_take",
                SO::NativeRcTryTake,
                vec![rc_u32],
                res_u32,
                false,
            ),
            (
                "rc_u32_ptr_eq",
                SO::RcPtrEq,
                vec![ref_rc_u32, ref_rc_u32],
                w.bool_ty,
                false,
            ),
            (
                "rc_u32_as_ptr",
                SO::NativeRcAsPtr,
                vec![ref_rc_u32],
                ptr_u32,
                false,
            ),
            (
                "rc_u32_into_raw",
                SO::NativeRcIntoRaw,
                vec![rc_u32],
                ptr_u32,
                false,
            ),
            (
                "rc_u32_from_raw",
                SO::NativeRcFromRaw,
                vec![ptr_u32],
                rc_u32,
                false,
            ),
            (
                "rc_u32_inc_strong",
                SO::NativeRcIncStrong,
                vec![ptr_u32],
                w.unit,
                false,
            ),
            (
                "rc_u32_dec_strong",
                SO::NativeRcDecStrong,
                vec![ptr_u32],
                w.unit,
                false,
            ),
            (
                "rc_u32_cyclic_alloc",
                SO::NativeRcNewCyclicAlloc,
                vec![],
                wk_u32,
                false,
            ),
            (
                "rc_u32_cyclic_init",
                SO::NativeRcNewCyclicInit,
                vec![wk_u32, w.u32_ty],
                rc_u32,
                false,
            ),
            ("wk_u32_new", SO::NativeWeakNew, vec![], wk_u32, false),
            (
                "wk_u32_clone",
                SO::NativeWeakClone,
                vec![ref_wk_u32],
                wk_u32,
                false,
            ),
            (
                "wk_u32_drop",
                SO::NativeWeakDrop,
                vec![mut_wk_u32],
                w.unit,
                false,
            ),
            (
                "wk_u32_upgrade",
                SO::NativeWeakUpgrade,
                vec![ref_wk_u32],
                opt_rc_u32,
                false,
            ),
            (
                "wk_u32_strong",
                SO::NativeWeakStrongCount,
                vec![ref_wk_u32],
                w.u32_ty,
                false,
            ),
            (
                "wk_u32_weak",
                SO::NativeWeakWeakCount,
                vec![ref_wk_u32],
                w.u32_ty,
                false,
            ),
            (
                "wk_u32_ptr_eq",
                SO::NativeWeakPtrEq,
                vec![ref_wk_u32, ref_wk_u32],
                w.bool_ty,
                false,
            ),
            (
                "wk_u32_as_ptr",
                SO::NativeWeakAsPtr,
                vec![ref_wk_u32],
                ptr_u32,
                false,
            ),
            (
                "wk_u32_into_raw",
                SO::NativeWeakIntoRaw,
                vec![wk_u32],
                ptr_u32,
                false,
            ),
            (
                "wk_u32_from_raw",
                SO::NativeWeakFromRaw,
                vec![ptr_u32],
                wk_u32,
                false,
            ),
            // Indirect droppable `Arc<DropObj>` with unwind tracking:
            (
                "arc_obj_new",
                SO::NativeRcNew,
                vec![w.drop_obj],
                rc_obj,
                true,
            ),
            (
                "arc_obj_deref",
                SO::NativeRcDeref,
                vec![ref_rc_obj],
                ref_obj,
                true,
            ),
            (
                "arc_obj_drop",
                SO::NativeRcDrop,
                vec![mut_rc_obj],
                w.unit,
                true,
            ),
            (
                "arc_obj_downgrade",
                SO::NativeRcDowngrade,
                vec![ref_rc_obj],
                wk_obj,
                true,
            ),
            (
                "arc_obj_try_take",
                SO::NativeRcTryTake,
                vec![rc_obj],
                res_obj,
                true,
            ),
            (
                "arc_obj_as_ptr",
                SO::NativeRcAsPtr,
                vec![ref_rc_obj],
                ptr_obj,
                true,
            ),
            (
                "arc_obj_into_raw",
                SO::NativeRcIntoRaw,
                vec![rc_obj],
                ptr_obj,
                true,
            ),
            (
                "arc_obj_from_raw",
                SO::NativeRcFromRaw,
                vec![ptr_obj],
                rc_obj,
                true,
            ),
            (
                "arc_obj_inc_strong",
                SO::NativeRcIncStrong,
                vec![ptr_obj],
                w.unit,
                true,
            ),
            (
                "arc_obj_dec_strong",
                SO::NativeRcDecStrong,
                vec![ptr_obj],
                w.unit,
                true,
            ),
            (
                "wk_obj_upgrade",
                SO::NativeWeakUpgrade,
                vec![ref_wk_obj],
                opt_rc_obj,
                true,
            ),
            (
                "wk_obj_drop",
                SO::NativeWeakDrop,
                vec![mut_wk_obj],
                w.unit,
                true,
            ),
            (
                "wk_obj_as_ptr",
                SO::NativeWeakAsPtr,
                vec![ref_wk_obj],
                ptr_obj,
                true,
            ),
            (
                "wk_obj_into_raw",
                SO::NativeWeakIntoRaw,
                vec![wk_obj],
                ptr_obj,
                true,
            ),
            (
                "wk_obj_from_raw",
                SO::NativeWeakFromRaw,
                vec![ptr_obj],
                wk_obj,
                true,
            ),
            // Sized ZST `Rc<()>`:
            ("rc_zst_new", SO::NativeRcNew, vec![w.unit], rc_zst, false),
            (
                "rc_zst_deref",
                SO::NativeRcDeref,
                vec![ref_rc_zst],
                ref_zst,
                false,
            ),
        ];

        let empty_items = ItemIndex::new();
        for (name, op_sem, arg_tys, ret_ty, unwind) in ops {
            let env = LowerTestEnv {
                heap: &heap,
                drop_glue: &dg,
                items: &empty_items,
                repr: CommittedReprBundle::EMPTY,
                track_unwind: unwind,
                str_repr: StrWireRepr::Bytes,
            };
            let emitted = w.lower_std_op(name, op_sem, arg_tys, ret_ty, &env);
            assert!(
                !emitted.contains("native_rc_hook"),
                "{name} must intercept instead of calling fallback:\n{emitted}"
            );
            assert_es2018_clean(&emitted);
            js.push_str(&emitted);
        }

        let script = format!(
            "{js}\n\
const assert = require('node:assert/strict');\n\
let _rcRawMap = null;\n\
let _rcDeadCell = null;\n\
const __rt = {{\n\
  js_abort(msg) {{ throw new Error('ABORT:' + msg); }},\n\
  rc_raw_map() {{ return _rcRawMap || (_rcRawMap = new WeakMap()); }},\n\
  rc_raw_get(p, mode) {{\n\
    if (p === null || typeof p !== 'object') return undefined;\n\
    const H = Object.prototype.hasOwnProperty;\n\
    if (mode === 0) return H.call(p, '$b') && p.$o === '$v' && p.$b !== null && typeof p.$b === 'object' ? p.$b : undefined;\n\
    if (mode === 1) {{\n\
      if (H.call(p, '$rc') && H.call(p, '$wc')) return p;\n\
      if (H.call(p, '$b') && H.call(p, '$o') && p.$b !== null && typeof p.$b === 'object') {{\n\
        const v = p.$b[p.$o];\n\
        if (v !== null && typeof v === 'object' && H.call(v, '$rc') && H.call(v, '$wc')) return v;\n\
      }}\n\
      return undefined;\n\
    }}\n\
    const m = __rt.rc_raw_map();\n\
    let c = m.get(p);\n\
    if (c !== undefined) return c;\n\
    if (mode === 2 && H.call(p, '$b') && H.call(p, '$o') && p.$b !== null && typeof p.$b === 'object') {{\n\
      const v = p.$b[p.$o];\n\
      if (v !== null && typeof v === 'object') return m.get(v);\n\
    }}\n\
    return undefined;\n\
  }},\n\
  rc_dead_cell() {{ return _rcDeadCell || (_rcDeadCell = {{ $rc: 0, $wc: 0, $v: undefined }}); }},\n\
  rc_bind(c) {{ return c; }},\n\
  rc_detach_clone(oldCell, sizedIndirect, cloneFn) {{\n\
    const v = oldCell.$v;\n\
    const fresh = cloneFn !== undefined ? cloneFn(v) : v;\n\
    return {{ $rc: 1, $wc: 1, $v: fresh }};\n\
  }},\n\
  rc_tombstone(c) {{\n\
    const v = c.$v;\n\
    if (v !== null && typeof v === 'object') {{\n\
      if (c.$rp === undefined) c.$rp = v;\n\
      if (Array.isArray(v)) v.length = 0;\n\
    }} else if (Array.isArray(c.$rp)) {{\n\
      c.$rp.length = 0;\n\
    }}\n\
  }},\n\
}};\n\
const slot = (v) => ({{ $b: [v], $o: 0 }});\n\
const dropped = [];\n\
let activeWeakDuringDrop = null;\n\
function drop_obj_glue(obj) {{\n\
  dropped.push(obj.id);\n\
  if (activeWeakDuringDrop) {{\n\
    assert.strictEqual(wk_obj_upgrade(slot(activeWeakDuringDrop)), null, 'upgrade during drop must return None');\n\
  }}\n\
  if (obj.id === 999) throw new Error('PANIC_IN_DROP');\n\
}}\n\
\n\
// 1. Sized direct Rc<u32> lifecycle, counts, is_unique, ptr_eq, get_mut_unchecked\n\
const r1 = rc_u32_new(42);\n\
assert.strictEqual(rc_u32_strong(slot(r1)), 1);\n\
assert.strictEqual(rc_u32_weak(slot(r1)), 0);\n\
assert.strictEqual(rc_u32_is_unique(slot(r1)), true);\n\
const d1 = rc_u32_deref(slot(r1));\n\
assert.strictEqual(d1.$b[d1.$o], 42);\n\
const m1 = rc_u32_get_mut_unchk(slot(r1));\n\
m1.$b[m1.$o] = 77;\n\
assert.strictEqual(d1.$b[d1.$o], 77);\n\
const r2 = rc_u32_clone(slot(r1));\n\
assert.strictEqual(rc_u32_strong(slot(r1)), 2);\n\
assert.strictEqual(rc_u32_is_unique(slot(r1)), false);\n\
assert.strictEqual(rc_u32_ptr_eq(slot(r1), slot(r2)), true);\n\
const rOther = rc_u32_new(77);\n\
assert.strictEqual(rc_u32_ptr_eq(slot(r1), slot(rOther)), false);\n\
\n\
// 2. TryTake: Err when strong == 2, Ok when strong == 1\n\
const ttErr = rc_u32_try_take(r2);\n\
assert.strictEqual(ttErr.TAG, 1);\n\
assert.strictEqual(rc_u32_strong(slot(r1)), 2);\n\
rc_u32_drop(slot(ttErr['0']));\n\
assert.strictEqual(rc_u32_strong(slot(r1)), 1);\n\
const w1 = rc_u32_downgrade(slot(r1));\n\
assert.strictEqual(rc_u32_weak(slot(r1)), 1);\n\
assert.strictEqual(rc_u32_is_unique(slot(r1)), false, 'is_unique must be false when weak exists');\n\
assert.strictEqual(wk_u32_strong(slot(w1)), 1);\n\
assert.strictEqual(wk_u32_weak(slot(w1)), 1);\n\
const ttOk = rc_u32_try_take(r1);\n\
assert.strictEqual(ttOk.TAG, 0);\n\
assert.strictEqual(ttOk['0'], 77);\n\
assert.strictEqual(wk_u32_strong(slot(w1)), 0);\n\
assert.strictEqual(wk_u32_weak(slot(w1)), 0, 'Weak::weak_count must return 0 when strong == 0');\n\
assert.strictEqual(wk_u32_upgrade(slot(w1)), null);\n\
wk_u32_drop(slot(w1));\n\
\n\
// 3. DetachWeak (make_mut when strong == 1 && weak > 0)\n\
const rd = rc_u32_new(100);\n\
const wd = rc_u32_downgrade(slot(rd));\n\
const rdSlot = slot(rd);\n\
rc_u32_detach_weak(rdSlot);\n\
const rdNew = rdSlot.$b[0];\n\
assert.strictEqual(rc_u32_strong(slot(rdNew)), 1);\n\
assert.strictEqual(rc_u32_weak(slot(rdNew)), 0);\n\
assert.strictEqual(rc_u32_is_unique(slot(rdNew)), true);\n\
assert.strictEqual(rc_u32_deref(slot(rdNew)).$b[rc_u32_deref(slot(rdNew)).$o], 100);\n\
assert.strictEqual(wk_u32_strong(slot(wd)), 0);\n\
assert.strictEqual(wk_u32_upgrade(slot(wd)), null);\n\
wk_u32_drop(slot(wd));\n\
\n\
// 4. Weak::new() dangling singleton semantics + raw round-trip\n\
const wn1 = wk_u32_new();\n\
const wn2 = wk_u32_new();\n\
assert.strictEqual(wk_u32_strong(slot(wn1)), 0);\n\
assert.strictEqual(wk_u32_weak(slot(wn1)), 0);\n\
assert.strictEqual(wk_u32_upgrade(slot(wn1)), null);\n\
assert.strictEqual(wk_u32_ptr_eq(slot(wn1), slot(wn2)), true);\n\
const wnClone = wk_u32_clone(slot(wn1));\n\
assert.strictEqual(wk_u32_ptr_eq(slot(wn1), slot(wnClone)), true);\n\
wk_u32_drop(slot(wnClone));\n\
const wnPtr = wk_u32_as_ptr(slot(wn1));\n\
assert.strictEqual(wnPtr, 4294967295);\n\
const wnRec = wk_u32_from_raw(wk_u32_into_raw(wn1));\n\
assert.strictEqual(wk_u32_ptr_eq(slot(wnRec), slot(wn2)), true);\n\
\n\
// 5. new_cyclic: strong=0 during init, exact weak count after init & on panic\n\
const cycW = rc_u32_cyclic_alloc();\n\
assert.strictEqual(wk_u32_strong(slot(cycW)), 0);\n\
assert.strictEqual(wk_u32_weak(slot(cycW)), 0);\n\
assert.strictEqual(wk_u32_upgrade(slot(cycW)), null);\n\
const cycSaved = wk_u32_clone(slot(cycW));\n\
const cycRc = rc_u32_cyclic_init(cycW, 555);\n\
assert.strictEqual(rc_u32_strong(slot(cycRc)), 1);\n\
assert.strictEqual(rc_u32_weak(slot(cycRc)), 1);\n\
const cycUp = wk_u32_upgrade(slot(cycSaved));\n\
assert.notStrictEqual(cycUp, null);\n\
assert.strictEqual(rc_u32_strong(slot(cycRc)), 2);\n\
assert.strictEqual(rc_u32_deref(slot(cycUp)).$b[rc_u32_deref(slot(cycUp)).$o], 555);\n\
rc_u32_drop(slot(cycUp));\n\
rc_u32_drop(slot(cycRc));\n\
assert.strictEqual(wk_u32_upgrade(slot(cycSaved)), null);\n\
wk_u32_drop(slot(cycSaved));\n\
// Panic before init drops alloc'd weak from $wc=1 to 0:\n\
const cycAbort = rc_u32_cyclic_alloc();\n\
wk_u32_drop(slot(cycAbort));\n\
assert.strictEqual(cycAbort.$wc, 0);\n\
\n\
// 6. Raw pointer round-trip on direct u32 & indirect DropObj (inc/dec strong, live & dead Weak)\n\
const rawP = rc_u32_into_raw(rdNew);\n\
rc_u32_inc_strong(rawP);\n\
const rawRec = rc_u32_from_raw(rawP);\n\
assert.strictEqual(rc_u32_strong(slot(rawRec)), 2);\n\
rc_u32_dec_strong(rawP);\n\
assert.strictEqual(rc_u32_strong(slot(rawRec)), 1);\n\
rc_u32_drop(slot(rawRec));\n\
\n\
const a1 = arc_obj_new({{ id: 10 }});\n\
const aw1 = arc_obj_downgrade(slot(a1));\n\
assert.strictEqual(arc_obj_deref(slot(a1)).id, 10);\n\
const ap1 = arc_obj_as_ptr(slot(a1));\n\
const awp1 = wk_obj_as_ptr(slot(aw1));\n\
assert.strictEqual(ap1, awp1, 'Weak::as_ptr must equal Arc::as_ptr while live');\n\
arc_obj_inc_strong(ap1);\n\
const aFromRaw = arc_obj_from_raw(arc_obj_into_raw(a1));\n\
arc_obj_dec_strong(ap1);\n\
activeWeakDuringDrop = aw1;\n\
arc_obj_drop(slot(aFromRaw));\n\
activeWeakDuringDrop = null;\n\
assert.deepStrictEqual(dropped, [10]);\n\
assert.strictEqual(aw1.$v, undefined);\n\
assert.strictEqual(aw1.$wc, 1);\n\
// Dead indirect Weak into_raw / from_raw round-trip!\n\
const deadWeakPtr = wk_obj_into_raw(aw1);\n\
const awRec = wk_obj_from_raw(deadWeakPtr);\n\
assert.strictEqual(awRec, aw1);\n\
assert.strictEqual(wk_obj_upgrade(slot(awRec)), null);\n\
wk_obj_drop(slot(awRec));\n\
assert.strictEqual(aw1.$wc, 0);\n\
\n\
// 7. Unwind safety in drop: $v cleared & $wc decremented even when drop_obj_glue throws!\n\
const aPanic = arc_obj_new({{ id: 999 }});\n\
const awPanic = arc_obj_downgrade(slot(aPanic));\n\
assert.throws(() => arc_obj_drop(slot(aPanic)), /PANIC_IN_DROP/);\n\
assert.strictEqual(awPanic.$rc, 0);\n\
assert.strictEqual(awPanic.$v, undefined);\n\
assert.strictEqual(awPanic.$wc, 1);\n\
wk_obj_drop(slot(awPanic));\n\
\n\
// 8. Sized ZST Rc<()>: distinct allocations have distinct stable deref sentinels matching Rc::as_ptr\n\
const z1 = rc_zst_new(undefined);\n\
const z2 = rc_zst_new(undefined);\n\
assert.strictEqual(rc_zst_deref(slot(z1)), rc_zst_deref(slot(z1)));\n\
assert.notStrictEqual(rc_zst_deref(slot(z1)), rc_zst_deref(slot(z2)));\n\
console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    fn native_rc_unsized_slice_str_dyn_and_drop_glue_execute_in_node() {
        use StandardOperation as SO;
        let mut w = RcTestWorld::new();
        let (rc_u8s, _wk_u8s) = w.mk_rc_pair(w.slice_u8, false);
        let (rc_pts, _wk_pts) = w.mk_rc_pair(w.slice_copy_pt, false);
        let (rc_objs, _wk_objs) = w.mk_rc_pair(w.slice_drop_obj, false);
        let (rc_str, _wk_str) = w.mk_rc_pair(w.str_ty, false);
        let (rc_dyn, _wk_dyn) = w.mk_rc_pair(w.dyn_trait, false);

        let vec_u8 = w.mk_vec(w.u8_ty);
        let ref_slice_u8 = w.mk_ref(w.slice_u8, false);
        let ref_slice_pts = w.mk_ref(w.slice_copy_pt, false);
        let ptr_slice_u8 = w.mk_raw_ptr(w.slice_u8, false);

        let ref_rc_u8s = w.mk_ref(rc_u8s, false);
        let mut_rc_u8s = w.mk_ref(rc_u8s, true);
        let ref_rc_pts = w.mk_ref(rc_pts, false);
        let mut_rc_objs = w.mk_ref(rc_objs, true);

        let ref_str = w.mk_ref(w.str_ty, false);
        let mut_str = w.mk_ref(w.str_ty, true);
        let ptr_str = w.mk_raw_ptr(w.str_ty, false);
        let ref_rc_str = w.mk_ref(rc_str, false);
        let mut_rc_str = w.mk_ref(rc_str, true);

        let ref_dyn = w.mk_ref(w.dyn_trait, false);
        let mut_dyn = w.mk_ref(w.dyn_trait, true);
        let ptr_dyn = w.mk_raw_ptr(w.dyn_trait, false);
        let ref_rc_dyn = w.mk_ref(rc_dyn, false);
        let mut_rc_dyn = w.mk_ref(rc_dyn, true);

        let heap = HeapPlan::test_unregistered().with_native_rc(true);
        let mut dg = DropGlueIndex::new();
        dg.insert(w.drop_obj, "drop_obj_glue".to_owned());

        let mut js = String::new();
        let ops: Vec<(&str, SO, Vec<TypeId>, TypeId, bool)> = vec![
            (
                "rc_u8s_from_vec",
                SO::NativeRcFromVec,
                vec![vec_u8],
                rc_u8s,
                false,
            ),
            (
                "rc_u8s_from_slice",
                SO::NativeRcFromSliceCopy,
                vec![ref_slice_u8],
                rc_u8s,
                false,
            ),
            (
                "rc_u8s_deref",
                SO::NativeRcDeref,
                vec![ref_rc_u8s],
                ref_slice_u8,
                false,
            ),
            (
                "rc_u8s_clone",
                SO::NativeRcClone,
                vec![ref_rc_u8s],
                rc_u8s,
                false,
            ),
            (
                "rc_u8s_drop",
                SO::NativeRcDrop,
                vec![mut_rc_u8s],
                w.unit,
                false,
            ),
            (
                "rc_u8s_ptr_eq",
                SO::RcPtrEq,
                vec![ref_rc_u8s, ref_rc_u8s],
                w.bool_ty,
                false,
            ),
            (
                "rc_u8s_into_raw",
                SO::NativeRcIntoRaw,
                vec![rc_u8s],
                ptr_slice_u8,
                false,
            ),
            (
                "rc_u8s_from_raw",
                SO::NativeRcFromRaw,
                vec![ptr_slice_u8],
                rc_u8s,
                false,
            ),
            (
                "rc_pts_from_slice",
                SO::NativeRcFromSliceCopy,
                vec![ref_slice_pts],
                rc_pts,
                false,
            ),
            (
                "rc_pts_deref",
                SO::NativeRcDeref,
                vec![ref_rc_pts],
                ref_slice_pts,
                false,
            ),
            (
                "rc_objs_drop_unwind",
                SO::NativeRcDrop,
                vec![mut_rc_objs],
                w.unit,
                true,
            ),
            (
                "rc_str_from_str",
                SO::NativeRcFromStr,
                vec![ref_str],
                rc_str,
                false,
            ),
            (
                "rc_str_from_string",
                SO::NativeRcFromString,
                vec![w.string_ty],
                rc_str,
                false,
            ),
            (
                "rc_str_deref",
                SO::NativeRcDeref,
                vec![ref_rc_str],
                ref_str,
                false,
            ),
            (
                "rc_str_get_mut",
                SO::NativeRcGetMutUnchecked,
                vec![mut_rc_str],
                mut_str,
                false,
            ),
            (
                "rc_str_into_raw",
                SO::NativeRcIntoRaw,
                vec![rc_str],
                ptr_str,
                false,
            ),
            (
                "rc_str_from_raw",
                SO::NativeRcFromRaw,
                vec![ptr_str],
                rc_str,
                false,
            ),
            (
                "rc_str_drop",
                SO::NativeRcDrop,
                vec![mut_rc_str],
                w.unit,
                false,
            ),
            (
                "rc_dyn_deref",
                SO::NativeRcDeref,
                vec![ref_rc_dyn],
                ref_dyn,
                false,
            ),
            (
                "rc_dyn_get_mut",
                SO::NativeRcGetMutUnchecked,
                vec![mut_rc_dyn],
                mut_dyn,
                false,
            ),
            (
                "rc_dyn_clone",
                SO::NativeRcClone,
                vec![ref_rc_dyn],
                rc_dyn,
                false,
            ),
            (
                "rc_dyn_drop",
                SO::NativeRcDrop,
                vec![mut_rc_dyn],
                w.unit,
                true,
            ),
            (
                "rc_dyn_into_raw",
                SO::NativeRcIntoRaw,
                vec![rc_dyn],
                ptr_dyn,
                false,
            ),
            (
                "rc_dyn_from_raw",
                SO::NativeRcFromRaw,
                vec![ptr_dyn],
                rc_dyn,
                false,
            ),
            (
                "rc_dyn_ptr_eq",
                SO::RcPtrEq,
                vec![ref_rc_dyn, ref_rc_dyn],
                w.bool_ty,
                false,
            ),
        ];

        let empty_items = ItemIndex::new();
        for (name, op_sem, arg_tys, ret_ty, unwind) in ops {
            let env = LowerTestEnv {
                heap: &heap,
                drop_glue: &dg,
                items: &empty_items,
                repr: CommittedReprBundle::EMPTY,
                track_unwind: unwind,
                str_repr: StrWireRepr::Bytes,
            };
            let emitted = w.lower_std_op(name, op_sem, arg_tys, ret_ty, &env);
            assert!(
                !emitted.contains("native_rc_hook"),
                "{name} must intercept instead of calling fallback:\n{emitted}"
            );
            assert_es2018_clean(&emitted);
            js.push_str(&emitted);
        }

        // Emit vtables for direct `u32` (must carry `$r: 1`) and indirect `DropObj` (no `$r`).
        let s_drop_u32 = w.interns.intern_str("drop_u32_vt");
        let s_drop_obj = w.interns.intern_str("drop_obj_glue");
        let lower_vt = |name: &str, concrete: TypeId, drop_sym: StrId| -> String {
            let body = Body::Vtable(VtableBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 50,
                    },
                    instantiation: 0,
                },
                concrete,
                trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    w.dyn_principal,
                )),
                drop_in_place: Some(DirectItemRef {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: 51,
                        },
                        instantiation: 0,
                    },
                    link_name: drop_sym,
                }),
                size: 4,
                align: NonZeroU64::new(4).unwrap(),
                methods: Vec::new(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let js_name = JsName::new(name.to_owned());
            let opts = Opts::default()
                .with_optimizer(OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed));
            let vtables = VtableIndex::new();
            let plans = WholeProgramPlans {
                vtables: &vtables,
                heap: &heap,
                ..WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &w.interns,
                table: &w.interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: StrWireRepr::Bytes,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let lowered =
                crate::lower::lower_item(&input, LoweringPhase::SizeProbe).expect("vtable lowers");
            jsast::stmt_to_string(&lowered.decl)
        };
        let vt_direct = lower_vt("VT_U32", w.u32_ty, s_drop_u32);
        let vt_indirect = lower_vt("VT_OBJ", w.drop_obj, s_drop_obj);
        assert!(
            vt_direct.contains("$r: 1"),
            "direct concrete vtable must set $r: 1:\n{vt_direct}"
        );
        assert!(
            !vt_indirect.contains("$r"),
            "indirect concrete vtable must omit $r:\n{vt_indirect}"
        );
        js.push_str(&vt_direct);
        js.push_str(&vt_indirect);

        let script = format!(
            "{js}\n\
const assert = require('node:assert/strict');\n\
let unwindDepth = 0;\n\
let _rcRawMap = null;\n\
let _rcDeadCell = null;\n\
const __rt = {{\n\
  js_abort(msg) {{ throw new Error('ABORT:' + msg); }},\n\
  is_abort(e) {{ return e instanceof Error && String(e.message).startsWith('ABORT:'); }},\n\
  rc_raw_map() {{ return _rcRawMap || (_rcRawMap = new WeakMap()); }},\n\
  rc_raw_get(p, mode) {{\n\
    if (p === null || typeof p !== 'object') return undefined;\n\
    const H = Object.prototype.hasOwnProperty;\n\
    if (mode === 0) return H.call(p, '$b') && p.$o === '$v' && p.$b !== null && typeof p.$b === 'object' ? p.$b : undefined;\n\
    if (mode === 1) {{\n\
      if (H.call(p, '$rc') && H.call(p, '$wc')) return p;\n\
      if (H.call(p, '$b') && H.call(p, '$o') && p.$b !== null && typeof p.$b === 'object') {{\n\
        const v = p.$b[p.$o];\n\
        if (v !== null && typeof v === 'object' && H.call(v, '$rc') && H.call(v, '$wc')) return v;\n\
      }}\n\
      return undefined;\n\
    }}\n\
    const m = __rt.rc_raw_map();\n\
    let c = m.get(p);\n\
    if (c !== undefined) return c;\n\
    if (mode === 2 && H.call(p, '$b') && H.call(p, '$o') && p.$b !== null && typeof p.$b === 'object') {{\n\
      const v = p.$b[p.$o];\n\
      if (v !== null && typeof v === 'object') return m.get(v);\n\
    }}\n\
    return undefined;\n\
  }},\n\
  rc_dead_cell() {{ return _rcDeadCell || (_rcDeadCell = {{ $rc: 0, $wc: 0, $v: undefined }}); }},\n\
  rc_bind(c) {{ return c; }},\n\
  rc_detach_clone(oldCell, sizedIndirect, cloneFn) {{\n\
    const v = oldCell.$v;\n\
    const fresh = cloneFn !== undefined ? cloneFn(v) : v;\n\
    return {{ $rc: 1, $wc: 1, $v: fresh }};\n\
  }},\n\
  rc_tombstone(c) {{\n\
    const v = c.$v;\n\
    if (v !== null && typeof v === 'object') {{\n\
      if (c.$rp === undefined) c.$rp = v;\n\
      if (Array.isArray(v)) v.length = 0;\n\
    }} else if (Array.isArray(c.$rp)) {{\n\
      c.$rp.length = 0;\n\
    }}\n\
  }},\n\
  unwind_enter() {{ unwindDepth++; }},\n\
  unwind_exit() {{ unwindDepth--; }},\n\
  bstr_bytes_mut(s) {{\n\
    const b = new Uint8Array(s.length);\n\
    for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i);\n\
    return {{ $b: b, $o: 0, $l: b.length }};\n\
  }},\n\
  bstr_of(b, o, l) {{\n\
    let s = '';\n\
    for (let i = 0; i < l; i++) s += String.fromCharCode(b[o + i]);\n\
    return s;\n\
  }},\n\
}};\n\
const slot = (v) => ({{ $b: [v], $o: 0 }});\n\
const drops = [];\n\
function drop_obj_glue(obj) {{\n\
  drops.push(obj.id);\n\
  if (obj.id === 2) throw new Error('ELEM2_PANIC');\n\
}}\n\
function drop_u32_vt(slotArg) {{\n\
  drops.push('u32:' + slotArg.$b[slotArg.$o]);\n\
}}\n\
\n\
// 1. Rc<[u8]> from_vec (non-empty & empty unique buffers), from_slice, deref, ptr_eq, raw round-trip\n\
const v1 = {{ buf: new Uint8Array([10, 20, 30, 40]), len: 3 }};\n\
const rs1 = rc_u8s_from_vec(v1);\n\
const sl1 = rc_u8s_deref(slot(rs1));\n\
assert.strictEqual(sl1.$l, 3);\n\
assert.strictEqual(sl1.$b[0], 10);\n\
assert.strictEqual(sl1.$b[2], 30);\n\
const rsClone = rc_u8s_clone(slot(rs1));\n\
assert.strictEqual(rc_u8s_ptr_eq(slot(rs1), slot(rsClone)), true);\n\
const sharedEmpty = new Uint8Array(0);\n\
const re1 = rc_u8s_from_vec({{ buf: sharedEmpty, len: 0 }});\n\
const re2 = rc_u8s_from_vec({{ buf: sharedEmpty, len: 0 }});\n\
assert.notStrictEqual(re1.$p.$v, re2.$p.$v, 'empty Rc<[u8]> must own unique buffer');\n\
const rawSl = rc_u8s_into_raw(rs1);\n\
const recSl = rc_u8s_from_raw(rawSl);\n\
assert.strictEqual(rc_u8s_ptr_eq(slot(recSl), slot(rsClone)), true);\n\
rc_u8s_drop(slot(rsClone));\n\
rc_u8s_drop(slot(recSl));\n\
assert.strictEqual(rsClone.$p.$v, undefined);\n\
const copied = rc_u8s_from_slice({{ $b: new Uint8Array([1, 2, 3, 4]), $o: 1, $l: 2 }});\n\
const csl = rc_u8s_deref(slot(copied));\n\
assert.deepStrictEqual(Array.from(csl.$b), [2, 3]);\n\
\n\
// 2. Rc<[CopyPt]> from_slice must clone elements so source mutations never alias!\n\
const ptsSrc = [{{ x: 1, y: 2 }}, {{ x: 3, y: 4 }}];\n\
const rcPts = rc_pts_from_slice({{ $b: ptsSrc, $o: 0, $l: 2 }});\n\
ptsSrc[0].x = 999;\n\
assert.strictEqual(rc_pts_deref(slot(rcPts)).$b[0].x, 1, 'Rc<[CopyPt]> must not alias source');\n\
\n\
// 3. Rc<[DropObj]> drop with unwind: elem 2 panics, elem 3 still drops, $v cleared & $wc dec'd!\n\
const rcObjs = {{ $p: {{ $rc: 1, $wc: 2, $v: [{{ id: 1 }}, {{ id: 2 }}, {{ id: 3 }}] }}, $m: 3 }};\n\
assert.throws(() => rc_objs_drop_unwind(slot(rcObjs)), /ELEM2_PANIC/);\n\
assert.deepStrictEqual(drops, [1, 2, 3]);\n\
assert.strictEqual(unwindDepth, 0);\n\
assert.strictEqual(rcObjs.$p.$v, undefined);\n\
assert.strictEqual(rcObjs.$p.$wc, 1);\n\
drops.length = 0;\n\
\n\
// 4. Rc<str>: from_str, from_string, deref (0-alloc), get_mut mutation + re-deref, raw round-trip\n\
const rStr1 = rc_str_from_str('abc');\n\
assert.strictEqual(rc_str_deref(slot(rStr1)), 'abc');\n\
const rStr2 = rc_str_from_string({{ s: 'xyz', cap: 8 }});\n\
assert.strictEqual(rc_str_deref(slot(rStr2)), 'xyz');\n\
const mutSl = rc_str_get_mut(slot(rStr1));\n\
mutSl.$b[0] = 65; // 'A'\n\
assert.strictEqual(rc_str_deref(slot(rStr1)), 'Abc', 'Rc<str> deref must observe get_mut writes');\n\
const recStr = rc_str_from_raw(rc_str_into_raw(rStr2));\n\
assert.strictEqual(rc_str_deref(slot(recStr)), 'xyz');\n\
rc_str_drop(slot(rStr1));\n\
rc_str_drop(slot(recStr));\n\
\n\
// 5. Rc<dyn Trait>: both direct concrete (VT_U32.$r === 1) and indirect concrete (VT_OBJ)\n\
const dynDirect = {{ $p: {{ $rc: 1, $wc: 1, $v: 42 }}, $m: VT_U32 }};\n\
const ddRef = rc_dyn_deref(slot(dynDirect));\n\
assert.strictEqual(ddRef.$m, VT_U32);\n\
assert.strictEqual(ddRef.$p.$b[ddRef.$p.$o], 42);\n\
const ddMut = rc_dyn_get_mut(slot(dynDirect));\n\
ddMut.$p.$b[ddMut.$p.$o] = 88;\n\
const ddRaw = rc_dyn_into_raw(dynDirect);\n\
const ddRec = rc_dyn_from_raw(ddRaw);\n\
assert.strictEqual(rc_dyn_ptr_eq(slot(dynDirect), slot(ddRec)), true);\n\
rc_dyn_drop(slot(ddRec));\n\
assert.deepStrictEqual(drops, ['u32:88']);\n\
drops.length = 0;\n\
\n\
const dynInd = {{ $p: {{ $rc: 1, $wc: 1, $v: {{ id: 7 }} }}, $m: VT_OBJ }};\n\
const diRef = rc_dyn_deref(slot(dynInd));\n\
assert.strictEqual(diRef.$p.id, 7);\n\
const diClone = rc_dyn_clone(slot(dynInd));\n\
const diRec = rc_dyn_from_raw(rc_dyn_into_raw(diClone));\n\
rc_dyn_drop(slot(dynInd));\n\
assert.deepStrictEqual(drops, []);\n\
rc_dyn_drop(slot(diRec));\n\
assert.deepStrictEqual(drops, [7]);\n\
console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    fn native_rc_inline_op_drop_canonical_drop_glue_and_native_vec_loops_execute_in_node() {
        use StandardOperation as SO;
        let mut w = RcTestWorld::new();
        let (rc_u32, wk_u32) = w.mk_rc_pair(w.u32_ty, false);
        let (rc_obj, wk_obj) = w.mk_rc_pair(w.drop_obj, false);
        let opt_rc_u32 = w.mk_option_null_niche(rc_u32);
        let mut_rc_u32 = w.mk_ref(rc_u32, true);
        let mut_rc_obj = w.mk_ref(rc_obj, true);
        let mut_wk_obj = w.mk_ref(wk_obj, true);

        let vec_rc_u32 = w.mk_vec(rc_u32);
        let ref_vec_rc_u32 = w.mk_ref(vec_rc_u32, false);
        let mut_vec_rc_u32 = w.mk_ref(vec_rc_u32, true);

        let vec_rc_obj = w.mk_vec(rc_obj);
        let ref_vec_rc_obj = w.mk_ref(vec_rc_obj, false);
        let mut_vec_rc_obj = w.mk_ref(vec_rc_obj, true);

        let heap = HeapPlan::test_unregistered().with_native_rc(true);
        let mut dg = DropGlueIndex::new();
        dg.insert(w.drop_obj, "drop_obj_glue".to_owned());

        let empty_items = ItemIndex::new();
        let base_env = LowerTestEnv {
            heap: &heap,
            drop_glue: &dg,
            items: &empty_items,
            repr: CommittedReprBundle::default(),
            track_unwind: false,
            str_repr: StrWireRepr::Bytes,
        };

        // 1. Canonical DropGlue in function.rs for Rc<u32>, Rc<DropObj>, Weak<DropObj>.
        let lower_canonical_dg = |name: &str, ty: TypeId, param_ty: TypeId| -> String {
            let sig = Signature {
                arguments: vec![param_ty],
                result: w.unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            };
            let func = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 20,
                    },
                    instantiation: 0,
                },
                sig: sig.clone(),
                values: IndexVec::from(vec![ValueDef {
                    ty: param_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                }]),
                cells: IndexVec::new(),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![ValueId(0)],
                    plain_ops: Vec::new(),
                    term: RTerm::Return(None),
                }]),
            };
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::drop_glue(ty),
                signature: sig,
            });
            w.lower_body_with_plans(name, &body, &func, &base_env)
        };
        let dg_rc_u32_js = lower_canonical_dg("dg_rc_u32", rc_u32, mut_rc_u32);
        let dg_rc_obj_js = lower_canonical_dg("dg_rc_obj", rc_obj, mut_rc_obj);
        let dg_wk_obj_js = lower_canonical_dg("dg_wk_obj", wk_obj, mut_wk_obj);
        assert!(
            dg_rc_u32_js.contains("$rc -= 1"),
            "expected $rc -= 1:\n{dg_rc_u32_js}"
        );
        assert!(
            dg_rc_obj_js.contains("drop_obj_glue"),
            "expected drop_obj_glue:\n{dg_rc_obj_js}"
        );
        assert!(
            dg_wk_obj_js.contains("$wc -= 1"),
            "expected $wc -= 1:\n{dg_wk_obj_js}"
        );

        // 2. Direct OpKind::Drop inlining in call/mod.rs (zero slot boxing, zero wrapper call).
        let s_should_not_call = w.interns.intern_str("should_not_call_drop_glue");
        let lower_inline_drop = |name: &str, val_ty: TypeId| -> String {
            let sig = Signature {
                arguments: vec![val_ty],
                result: w.unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            };
            let func = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 21,
                    },
                    instantiation: 0,
                },
                sig: sig.clone(),
                values: IndexVec::from(vec![ValueDef {
                    ty: val_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                }]),
                cells: IndexVec::from(vec![mires_jir_ssa::repr::CellDef {
                    ty: val_ty,
                    boxed: true,
                    preserve_identity: false,
                    origin: OriginId(0),
                }]),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![ValueId(0)],
                    plain_ops: vec![
                        Op {
                            result: None,
                            origin: OriginId(0),
                            kind: OpKind::CellAlloc(mires_jir_ssa::repr::CellId(0)),
                        },
                        Op {
                            result: None,
                            origin: OriginId(0),
                            kind: OpKind::CellStore {
                                cell: mires_jir_ssa::repr::CellId(0),
                                v: ValueId(0),
                            },
                        },
                        Op {
                            result: None,
                            origin: OriginId(0),
                            kind: OpKind::Drop {
                                root: Root::Cell(mires_jir_ssa::repr::CellId(0)),
                                path: Vec::new(),
                                glue: DropGlue::Direct(DirectItemRef {
                                    item: ItemId {
                                        definition: DefinitionId {
                                            crate_id: 9,
                                            local_hash: 22,
                                        },
                                        instantiation: 0,
                                    },
                                    link_name: s_should_not_call,
                                }),
                            },
                        },
                    ],
                    term: RTerm::Return(None),
                }]),
            };
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: sig,
            });
            w.lower_body_with_plans(name, &body, &func, &base_env)
        };
        let inline_rc_js = lower_inline_drop("inline_drop_rc_u32", rc_u32);
        let inline_opt_js = lower_inline_drop("inline_drop_opt_rc_u32", opt_rc_u32);
        let inline_wk_js = lower_inline_drop("inline_drop_wk_u32", wk_u32);
        for (label, code) in [
            ("inline_drop_rc_u32", &inline_rc_js),
            ("inline_drop_opt_rc_u32", &inline_opt_js),
            ("inline_drop_wk_u32", &inline_wk_js),
        ] {
            assert!(
                !code.contains("should_not_call_drop_glue") && !code.contains("$b:"),
                "{label} must inline directly without slot boxing or glue call:\n{code}"
            );
        }

        // 3. NativeVec<Rc<u32>> and NativeVec<Rc<DropObj>> clone/clear/truncate loops.
        let vec_u32_clone = w.lower_std_op(
            "vec_rc_u32_clone",
            SO::VecClone,
            vec![ref_vec_rc_u32],
            vec_rc_u32,
            &base_env,
        );
        let vec_u32_clear = w.lower_std_op(
            "vec_rc_u32_clear",
            SO::VecClear,
            vec![mut_vec_rc_u32],
            w.unit,
            &base_env,
        );
        let vec_obj_clone = w.lower_std_op(
            "vec_rc_obj_clone",
            SO::VecClone,
            vec![ref_vec_rc_obj],
            vec_rc_obj,
            &base_env,
        );
        let vec_obj_trunc = w.lower_std_op(
            "vec_rc_obj_trunc",
            SO::VecTruncate,
            vec![mut_vec_rc_obj, w.u32_ty],
            w.unit,
            &base_env,
        );
        for (label, code) in [
            ("vec_rc_u32_clone", &vec_u32_clone),
            ("vec_rc_u32_clear", &vec_u32_clear),
            ("vec_rc_obj_clone", &vec_obj_clone),
            ("vec_rc_obj_trunc", &vec_obj_trunc),
        ] {
            assert!(
                !code.contains("native_rc_hook") && !code.contains(".strong"),
                "{label} must inline NativeRc $rc updates instead of RcInner/fallback:\n{code}"
            );
        }

        // 4. Coexistence check: when `rc_u32` IS committed in `rc_cell_ops`, NativeRc declines!
        let mut rc_cell_ops = BTreeMap::new();
        rc_cell_ops.insert(
            JsName::new("rc_u32_committed_new".to_owned()),
            RcCellInlineOp {
                op: SO::RcNew,
                payload_indirect: false,
                payload_zst: false,
                rc_payload: Some(RcPayloadKind::Sized {
                    indirect: false,
                    zst: false,
                }),
                rc_direct: true,
                guard_direct: false,
                lock_ok_repr: None,
            },
        );
        let mut items = ItemIndex::new();
        items.insert(
            ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 500,
                },
                instantiation: 0,
            },
            ItemEntry {
                name: "rc_u32_committed_new".to_owned(),
                params: Some(1),
                result: Some(rc_u32),
                arguments: vec![w.u32_ty],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: Some(SO::RcNew),
            },
        );
        let committed_sig = Signature {
            arguments: vec![w.u32_ty],
            result: rc_u32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let committed_func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 25,
                },
                instantiation: 0,
            },
            sig: committed_sig.clone(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: w.u32_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: rc_u32,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![Op {
                    result: Some(ValueId(1)),
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 501,
                                },
                                instantiation: 0,
                            },
                            link_name: w.s_hook,
                        },
                        args: vec![ValueId(0)],
                        track_caller: CallerLocation::NotTracked,
                        semantic: CallSemantic::Standard(SO::NativeRcNew),
                    },
                }],
                term: RTerm::Return(Some(ValueId(1))),
            }]),
        };
        let committed_body = Body::Function(FnBody {
            item: committed_func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: committed_sig,
        });
        let committed_env = LowerTestEnv {
            heap: &heap,
            drop_glue: &dg,
            items: &items,
            repr: CommittedReprBundle {
                rc_cell_ops: Some(&rc_cell_ops),
                has_rc_cell: true,
                ..CommittedReprBundle::EMPTY
            },
            track_unwind: false,
            str_repr: StrWireRepr::Bytes,
        };
        let committed_js = w.lower_body_with_plans(
            "committed_must_not_hijack",
            &committed_body,
            &committed_func,
            &committed_env,
        );
        assert!(
            committed_js.contains("native_rc_hook"),
            "rc_cell-committed Rc<u32> must not be hijacked by NativeRc:\n{committed_js}"
        );

        // Execute all lowered canonical DropGlue, inline OpKind::Drop, and NativeVec loops in Node.js!
        let script = format!(
            "{dg_rc_u32_js}{dg_rc_obj_js}{dg_wk_obj_js}\
             {inline_rc_js}{inline_opt_js}{inline_wk_js}\
             {vec_u32_clone}{vec_u32_clear}{vec_obj_clone}{vec_obj_trunc}\n\
const assert = require('node:assert/strict');\n\
const __rt = {{ _nv_ea: Object.freeze([]), rc_tombstone: (c) => {{ const v = c.$v; if (v !== null && typeof v === 'object') {{ if (c.$tp === undefined) c.$tp = v; if (Array.isArray(v)) v.length = 0; }} }} }};\n\
const slot = (v) => ({{ $b: [v], $o: 0 }});\n\
const dropped = [];\n\
function drop_obj_glue(obj) {{ dropped.push(obj.id); }}\n\
\n\
// Canonical DropGlue tests:\n\
const c1 = {{ $rc: 2, $wc: 1, $v: 5 }};\n\
dg_rc_u32(slot(c1));\n\
assert.strictEqual(c1.$rc, 1);\n\
assert.strictEqual(c1.$v, 5);\n\
dg_rc_u32(slot(c1));\n\
assert.strictEqual(c1.$rc, 0);\n\
assert.strictEqual(c1.$wc, 0);\n\
assert.strictEqual(c1.$v, undefined);\n\
\n\
const co = {{ $rc: 1, $wc: 2, $v: {{ id: 42 }} }};\n\
dg_rc_obj(slot(co));\n\
assert.deepStrictEqual(dropped, [42]);\n\
assert.strictEqual(co.$wc, 1);\n\
dg_wk_obj(slot(co));\n\
assert.strictEqual(co.$wc, 0);\n\
dropped.length = 0;\n\
\n\
// Direct OpKind::Drop inline tests:\n\
const c2 = {{ $rc: 1, $wc: 1, $v: 99 }};\n\
inline_drop_rc_u32(c2);\n\
assert.strictEqual(c2.$rc, 0);\n\
assert.strictEqual(c2.$v, undefined);\n\
inline_drop_opt_rc_u32(null);\n\
const c3 = {{ $rc: 2, $wc: 1, $v: 11 }};\n\
inline_drop_opt_rc_u32(c3);\n\
assert.strictEqual(c3.$rc, 1);\n\
const cw = {{ $rc: 0, $wc: 1, $v: 7 }};\n\
inline_drop_wk_u32(cw);\n\
assert.strictEqual(cw.$wc, 0);\n\
assert.strictEqual(cw.$v, undefined);\n\
\n\
// NativeVec<Rc<u32>> clone & clear:\n\
const a = {{ $rc: 1, $wc: 1, $v: 1 }};\n\
const b = {{ $rc: 1, $wc: 1, $v: 2 }};\n\
const vu = {{ buf: [a, b], len: 2 }};\n\
const vu2 = vec_rc_u32_clone(vu);\n\
assert.strictEqual(vu2.len, 2);\n\
assert.strictEqual(a.$rc, 2);\n\
assert.strictEqual(b.$rc, 2);\n\
vec_rc_u32_clear(vu);\n\
assert.strictEqual(vu.len, 0);\n\
assert.strictEqual(a.$rc, 1);\n\
assert.strictEqual(b.$rc, 1);\n\
vec_rc_u32_clear(vu2);\n\
assert.strictEqual(a.$rc, 0);\n\
assert.strictEqual(a.$v, undefined);\n\
assert.strictEqual(b.$rc, 0);\n\
assert.strictEqual(b.$v, undefined);\n\
\n\
// NativeVec<Rc<DropObj>> clone & truncate:\n\
const o1 = {{ $rc: 1, $wc: 1, $v: {{ id: 101 }} }};\n\
const o2 = {{ $rc: 1, $wc: 1, $v: {{ id: 102 }} }};\n\
const o3 = {{ $rc: 1, $wc: 1, $v: {{ id: 103 }} }};\n\
const vo = {{ buf: [o1, o2, o3], len: 3 }};\n\
const vo2 = vec_rc_obj_clone(vo);\n\
assert.strictEqual(o2.$rc, 2);\n\
vec_rc_obj_trunc(vo, 1);\n\
assert.strictEqual(vo.len, 1);\n\
assert.deepStrictEqual(dropped, [], 'clones in vo2 keep o2/o3 alive');\n\
vec_rc_obj_trunc(vo2, 1);\n\
assert.deepStrictEqual(dropped, [102, 103]);\n\
assert.strictEqual(o2.$v, undefined);\n\
assert.strictEqual(o3.$v, undefined);\n\
console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Node execution tests for NativeRc ZST (indirect & direct), Dyn-over-ZST, coerced ZST Slice, and frozen dead Weak<dyn Trait> raw-pointer round-trips"
    )]
    fn native_rc_zst_dyn_and_slice_raw_ptr_round_trip_execute_in_node() {
        use StandardOperation as SO;
        let mut w = RcTestWorld::new();

        // 1. Real rustc-shaped indirect ZST struct (`struct NoopWake;` -> `is_indirect = true, is_zst = true`).
        let s_noop_wake = w.interns.intern_str("NoopWake");
        let noop_wake = w.insert_struct(
            DefinitionId {
                crate_id: 5,
                local_hash: 20,
            },
            s_noop_wake,
            None,
            Vec::new(),
            Vec::new(),
            LayoutFacts::zst(),
            true,
            StructMeta::default(),
        );
        let (arc_nw, wk_nw) = w.mk_rc_pair(noop_wake, true);
        let ref_arc_nw = w.mk_ref(arc_nw, false);
        let mut_arc_nw = w.mk_ref(arc_nw, true);
        let ref_wk_nw = w.mk_ref(wk_nw, false);
        let mut_wk_nw = w.mk_ref(wk_nw, true);
        let ptr_nw = w.mk_raw_ptr(noop_wake, false);

        // 2. Direct ZST (e.g. `MaybeUninit<()>` crossing transparent union -> `is_indirect = false, is_zst = true`).
        let zst_dir = w.insert_plain(TypeKind::Tuple(Vec::new()), LayoutFacts::zst(), false, None);
        let (arc_zd, wk_zd) = w.mk_rc_pair(zst_dir, true);
        let ref_arc_zd = w.mk_ref(arc_zd, false);
        let ref_wk_zd = w.mk_ref(wk_zd, false);
        let ptr_zd = w.mk_raw_ptr(zst_dir, false);

        // 3. `Arc<dyn Trait>` / `Weak<dyn Trait>` (exercised with ZST vtable omitting `$r` and frozen dead cell).
        let (arc_dyn, wk_dyn) = w.mk_rc_pair(w.dyn_trait, true);
        let ref_arc_dyn = w.mk_ref(arc_dyn, false);
        let ref_wk_dyn = w.mk_ref(wk_dyn, false);
        let ptr_dyn = w.mk_raw_ptr(w.dyn_trait, false);

        // 4. `Rc<[NoopWake]>` / `Weak<[NoopWake]>` (exercised with `$v: undefined` from coerced `Rc<[NoopWake; N]>`).
        let slice_nw = w.insert_plain(
            TypeKind::Slice(noop_wake),
            LayoutFacts::unsized_layout(0, NonZeroU64::MIN),
            false,
            None,
        );
        let (rc_sl_nw, wk_sl_nw) = w.mk_rc_pair(slice_nw, false);
        let ref_rc_sl_nw = w.mk_ref(rc_sl_nw, false);
        let ref_wk_sl_nw = w.mk_ref(wk_sl_nw, false);
        let ptr_sl_nw = w.mk_raw_ptr(slice_nw, false);

        let heap = HeapPlan::test_unregistered().with_native_rc(true);
        let dg = DropGlueIndex::new();
        let empty_items = ItemIndex::new();

        let ops: Vec<(&str, SO, Vec<TypeId>, TypeId, bool)> = vec![
            // Indirect ZST `Arc<NoopWake>` + `Weak<NoopWake>` (exact `Waker::from(Arc::new(NoopWake))` flow)
            (
                "arc_nw_new",
                SO::NativeRcNew,
                vec![noop_wake],
                arc_nw,
                false,
            ),
            (
                "arc_nw_drop",
                SO::NativeRcDrop,
                vec![mut_arc_nw],
                w.unit,
                false,
            ),
            (
                "arc_nw_strong",
                SO::NativeRcStrongCount,
                vec![ref_arc_nw],
                w.u32_ty,
                false,
            ),
            (
                "arc_nw_downgrade",
                SO::NativeRcDowngrade,
                vec![ref_arc_nw],
                wk_nw,
                false,
            ),
            (
                "arc_nw_as_ptr",
                SO::NativeRcAsPtr,
                vec![ref_arc_nw],
                ptr_nw,
                false,
            ),
            (
                "arc_nw_into_raw",
                SO::NativeRcIntoRaw,
                vec![arc_nw],
                ptr_nw,
                false,
            ),
            (
                "arc_nw_from_raw",
                SO::NativeRcFromRaw,
                vec![ptr_nw],
                arc_nw,
                false,
            ),
            (
                "arc_nw_inc_strong",
                SO::NativeRcIncStrong,
                vec![ptr_nw],
                w.unit,
                false,
            ),
            (
                "arc_nw_dec_strong",
                SO::NativeRcDecStrong,
                vec![ptr_nw],
                w.unit,
                false,
            ),
            ("wk_nw_new", SO::NativeWeakNew, Vec::new(), wk_nw, false),
            (
                "wk_nw_as_ptr",
                SO::NativeWeakAsPtr,
                vec![ref_wk_nw],
                ptr_nw,
                false,
            ),
            (
                "wk_nw_into_raw",
                SO::NativeWeakIntoRaw,
                vec![wk_nw],
                ptr_nw,
                false,
            ),
            (
                "wk_nw_from_raw",
                SO::NativeWeakFromRaw,
                vec![ptr_nw],
                wk_nw,
                false,
            ),
            (
                "wk_nw_drop",
                SO::NativeWeakDrop,
                vec![mut_wk_nw],
                w.unit,
                false,
            ),
            // Direct ZST `Arc<MaybeUninit<()>>` + `Weak<MaybeUninit<()>>`
            ("arc_zd_new", SO::NativeRcNew, vec![zst_dir], arc_zd, false),
            (
                "arc_zd_downgrade",
                SO::NativeRcDowngrade,
                vec![ref_arc_zd],
                wk_zd,
                false,
            ),
            (
                "arc_zd_as_ptr",
                SO::NativeRcAsPtr,
                vec![ref_arc_zd],
                ptr_zd,
                false,
            ),
            (
                "arc_zd_into_raw",
                SO::NativeRcIntoRaw,
                vec![arc_zd],
                ptr_zd,
                false,
            ),
            (
                "arc_zd_from_raw",
                SO::NativeRcFromRaw,
                vec![ptr_zd],
                arc_zd,
                false,
            ),
            (
                "wk_zd_as_ptr",
                SO::NativeWeakAsPtr,
                vec![ref_wk_zd],
                ptr_zd,
                false,
            ),
            (
                "wk_zd_into_raw",
                SO::NativeWeakIntoRaw,
                vec![wk_zd],
                ptr_zd,
                false,
            ),
            (
                "wk_zd_from_raw",
                SO::NativeWeakFromRaw,
                vec![ptr_zd],
                wk_zd,
                false,
            ),
            // `Arc<dyn Trait>` / `Weak<dyn Trait>`
            (
                "arc_dyn_as_ptr",
                SO::NativeRcAsPtr,
                vec![ref_arc_dyn],
                ptr_dyn,
                false,
            ),
            (
                "arc_dyn_into_raw",
                SO::NativeRcIntoRaw,
                vec![arc_dyn],
                ptr_dyn,
                false,
            ),
            (
                "arc_dyn_from_raw",
                SO::NativeRcFromRaw,
                vec![ptr_dyn],
                arc_dyn,
                false,
            ),
            (
                "wk_dyn_as_ptr",
                SO::NativeWeakAsPtr,
                vec![ref_wk_dyn],
                ptr_dyn,
                false,
            ),
            (
                "wk_dyn_into_raw",
                SO::NativeWeakIntoRaw,
                vec![wk_dyn],
                ptr_dyn,
                false,
            ),
            (
                "wk_dyn_from_raw",
                SO::NativeWeakFromRaw,
                vec![ptr_dyn],
                wk_dyn,
                false,
            ),
            // `Rc<[NoopWake]>` / `Weak<[NoopWake]>`
            (
                "rc_sl_nw_as_ptr",
                SO::NativeRcAsPtr,
                vec![ref_rc_sl_nw],
                ptr_sl_nw,
                false,
            ),
            (
                "rc_sl_nw_into_raw",
                SO::NativeRcIntoRaw,
                vec![rc_sl_nw],
                ptr_sl_nw,
                false,
            ),
            (
                "rc_sl_nw_from_raw",
                SO::NativeRcFromRaw,
                vec![ptr_sl_nw],
                rc_sl_nw,
                false,
            ),
            (
                "wk_sl_nw_as_ptr",
                SO::NativeWeakAsPtr,
                vec![ref_wk_sl_nw],
                ptr_sl_nw,
                false,
            ),
            (
                "wk_sl_nw_into_raw",
                SO::NativeWeakIntoRaw,
                vec![wk_sl_nw],
                ptr_sl_nw,
                false,
            ),
            (
                "wk_sl_nw_from_raw",
                SO::NativeWeakFromRaw,
                vec![ptr_sl_nw],
                wk_sl_nw,
                false,
            ),
        ];

        let mut js = String::new();
        for (name, op_sem, arg_tys, ret_ty, unwind) in ops {
            let env = LowerTestEnv {
                heap: &heap,
                drop_glue: &dg,
                items: &empty_items,
                repr: CommittedReprBundle::EMPTY,
                track_unwind: unwind,
                str_repr: StrWireRepr::Bytes,
            };
            let emitted = w.lower_std_op(name, op_sem, arg_tys, ret_ty, &env);
            assert!(
                !emitted.contains("native_rc_hook"),
                "{name} must intercept instead of calling fallback:\n{emitted}"
            );
            assert_es2018_clean(&emitted);
            js.push_str(&emitted);
        }

        let script = format!(
            "'use strict';\n\
{js}\n\
const assert = require('node:assert/strict');\n\
let _rcRawMap = null;\n\
let _rcDeadCell = null;\n\
const __rt = {{\n\
  js_abort(msg) {{ throw new Error('ABORT:' + msg); }},\n\
  rc_raw_map() {{ return _rcRawMap || (_rcRawMap = new WeakMap()); }},\n\
  rc_raw_get(p, mode) {{\n\
    if (p === null || typeof p !== 'object') return undefined;\n\
    const H = Object.prototype.hasOwnProperty;\n\
    if (mode === 0) return H.call(p, '$b') && p.$o === '$v' && p.$b !== null && typeof p.$b === 'object' ? p.$b : undefined;\n\
    const m = __rt.rc_raw_map();\n\
    let c = m.get(p);\n\
    if (c !== undefined) return c;\n\
    if (mode === 2 && H.call(p, '$b') && H.call(p, '$o') && p.$b !== null && typeof p.$b === 'object') {{\n\
      const v = p.$b[p.$o];\n\
      if (v !== null && typeof v === 'object') return m.get(v);\n\
    }}\n\
    return undefined;\n\
  }},\n\
  rc_dead_cell() {{ return _rcDeadCell || (_rcDeadCell = Object.freeze({{ $rc: 0, $wc: 0, $v: undefined }})); }},\n\
  rc_tombstone(c) {{ const v = c.$v; if (v !== null && typeof v === 'object') {{ if (c.$tp === undefined) c.$tp = v; if (Array.isArray(v)) v.length = 0; }} }},\n\
}};\n\
const slot = (v) => ({{ $b: [v], $o: 0 }});\n\
\n\
// 1. Indirect ZST `Arc<NoopWake>`: Waker::from(Arc::new(NoopWake)) full lifecycle\n\
const a1 = arc_nw_new(undefined);\n\
const a2 = arc_nw_new(undefined);\n\
assert.strictEqual(a1.$v, undefined);\n\
const p1 = arc_nw_as_ptr(slot(a1));\n\
const p2 = arc_nw_as_ptr(slot(a2));\n\
assert.strictEqual(typeof p1, 'object');\n\
assert.notStrictEqual(p1, null);\n\
assert.strictEqual(p1, arc_nw_as_ptr(slot(a1)));\n\
assert.notStrictEqual(p1, p2, 'distinct Arc<NoopWake> allocations must have distinct raw pointers');\n\
const w1 = arc_nw_downgrade(slot(a1));\n\
assert.strictEqual(wk_nw_as_ptr(slot(w1)), p1, 'Weak::as_ptr must equal Arc::as_ptr');\n\
const raw1 = arc_nw_into_raw(a1);\n\
assert.strictEqual(raw1, p1);\n\
arc_nw_inc_strong(raw1);\n\
assert.strictEqual(arc_nw_strong(slot(a1)), 2);\n\
const rec1 = arc_nw_from_raw(raw1);\n\
assert.strictEqual(rec1, a1);\n\
arc_nw_dec_strong(raw1);\n\
assert.strictEqual(arc_nw_strong(slot(rec1)), 1);\n\
arc_nw_drop(slot(rec1));\n\
assert.strictEqual(a1.$rc, 0);\n\
assert.strictEqual(a1.$wc, 1);\n\
assert.strictEqual(wk_nw_as_ptr(slot(w1)), p1, 'Weak::as_ptr must keep same sentinel after strong drop');\n\
const rawW1 = wk_nw_into_raw(w1);\n\
assert.strictEqual(rawW1, p1);\n\
const recW1 = wk_nw_from_raw(rawW1);\n\
assert.strictEqual(recW1, w1);\n\
wk_nw_drop(slot(recW1));\n\
assert.strictEqual(a1.$wc, 0);\n\
const deadNw = wk_nw_new();\n\
assert.strictEqual(wk_nw_as_ptr(slot(deadNw)), 4294967295);\n\
assert.strictEqual(wk_nw_from_raw(wk_nw_into_raw(deadNw)), __rt.rc_dead_cell());\n\
assert.throws(() => arc_nw_from_raw({{}}), /ABORT:Rc::from_raw/);\n\
assert.throws(() => wk_nw_from_raw({{}}), /ABORT:Weak::from_raw/);\n\
\n\
// 2. Direct ZST `Arc<MaybeUninit<()>>` (`indirect: false, zst: true`)\n\
const zd = arc_zd_new(undefined);\n\
const wzd = arc_zd_downgrade(slot(zd));\n\
const pzd = arc_zd_as_ptr(slot(zd));\n\
assert.strictEqual(typeof pzd, 'object');\n\
assert.strictEqual(wk_zd_as_ptr(slot(wzd)), pzd);\n\
assert.strictEqual(arc_zd_from_raw(arc_zd_into_raw(zd)), zd);\n\
assert.strictEqual(wk_zd_from_raw(wk_zd_into_raw(wzd)), wzd);\n\
\n\
// 3. `Arc<NoopWake> as Arc<dyn Trait>` & frozen `Weak::<NoopWake>::new() as Weak<dyn Trait>`\n\
const vtZst = [null, 0, 1]; // ZST concrete vtable omits `$r`\n\
const ad = {{ $p: a2, $m: vtZst }};\n\
const dynPtr = arc_dyn_as_ptr(slot(ad));\n\
assert.strictEqual(dynPtr.$p, p2, 'Arc<dyn Trait>::as_ptr must share concrete ZST $rp sentinel');\n\
const rawDyn = arc_dyn_into_raw(ad);\n\
assert.strictEqual(rawDyn.$p, p2);\n\
const recDyn = arc_dyn_from_raw(rawDyn);\n\
assert.strictEqual(recDyn.$p, a2);\n\
assert.strictEqual(recDyn.$m, vtZst);\n\
const wdLive = {{ $p: a2, $m: vtZst }};\n\
const rawWd = wk_dyn_into_raw(wdLive);\n\
assert.strictEqual(rawWd.$p, p2);\n\
const recWd = wk_dyn_from_raw(rawWd);\n\
assert.strictEqual(recWd.$p, a2);\n\
const wdFrozen = {{ $p: __rt.rc_dead_cell(), $m: vtZst }};\n\
const rawWdFrozen = wk_dyn_into_raw(wdFrozen);\n\
assert.strictEqual(rawWdFrozen.$p, 4294967295);\n\
const recWdFrozen = wk_dyn_from_raw(rawWdFrozen);\n\
assert.strictEqual(recWdFrozen.$p, __rt.rc_dead_cell());\n\
assert.strictEqual(recWdFrozen.$m, vtZst);\n\
assert.throws(() => wk_dyn_from_raw({{ $p: {{}}, $m: vtZst }}), /ABORT:Weak::from_raw/);\n\
\n\
// 4. Coerced `Rc<[NoopWake; 3]> -> Rc<[NoopWake]>` (`$v: undefined` on slice cell)\n\
const slCell = {{ $rc: 1, $wc: 1, $v: undefined }};\n\
const rcSl = {{ $p: slCell, $m: 3 }};\n\
const slPtr = rc_sl_nw_as_ptr(slot(rcSl));\n\
assert.ok(Array.isArray(slPtr.$b));\n\
assert.strictEqual(slPtr.$l, 3);\n\
assert.strictEqual(wk_sl_nw_as_ptr(slot(rcSl)).$b, slPtr.$b);\n\
const recSl = rc_sl_nw_from_raw(rc_sl_nw_into_raw(rcSl));\n\
assert.strictEqual(recSl.$p, slCell);\n\
assert.strictEqual(recSl.$m, 3);\n\
const recWkSl = wk_sl_nw_from_raw(wk_sl_nw_into_raw(rcSl));\n\
assert.strictEqual(recWkSl.$p, slCell);\n\
assert.strictEqual(recWkSl.$m, 3);\n\
console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    fn virtual_call_unwraps_dispatch_from_dyn_struct_receivers() {
        use crate::lower::js::call::Lowered;
        use crate::lower::js::JsCx;
        use mires_object::jir::semantic::{DefinitionId, TraitRefKey};
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, IntFacts, IntWidth, LayoutFacts, NominalAbi,
            PinnedBoundary, PointerForm, StructMeta, TransparentField, TypeDescriptor, TypeKind,
        };

        let mut interns = Interns::new();
        let s_ptr = interns.intern_str("ptr");
        let s_phantom = interns.intern_str("phantom");
        let s_alloc = interns.intern_str("alloc");
        let s_strong = interns.intern_str("strong");
        let s_value = interns.intern_str("value");
        let s_rc = interns.intern_str("Rc");
        let s_rc_inner = interns.intern_str("RcInner");
        let s_pin = interns.intern_str("Pin");
        let s_box_custom = interns.intern_str("Box");

        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let align8 = std::num::NonZeroU64::new(8).unwrap();

        let t_unit = TypeId(0);
        let t_u32 = TypeId(1);
        let t_dyn = TypeId(2);
        let t_rc_inner_dyn = TypeId(3);
        let t_raw_rc_inner_dyn = TypeId(4);
        let t_rc_dyn = TypeId(5);
        let t_pin_rc_dyn = TypeId(6);
        let t_raw_dyn = TypeId(7);
        let t_box_custom_dyn = TypeId(8);

        let principal = DefinitionId {
            crate_id: 7,
            local_hash: 42,
        };
        let make_indirect = |id: TypeId| {
            let mut f = JsFacts::plain(id);
            f.is_indirect = true;
            f.needs_clone = true;
            f.is_freeze = true;
            f
        };

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                shape: mires_object::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_u32)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_dyn,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(TraitRefKey::non_generic(principal)),
                auto: Vec::new(),
            },
            layout: LayoutFacts::unsized_layout(0, align8),
            js: JsFacts::plain(t_dyn),
        });
        let mut rc_inner_js = make_indirect(t_rc_inner_dyn);
        rc_inner_js.shape = mires_object::jir::types::JsShape::UnsizedTail(TransparentField {
            field: mires_object::jir::FieldIdx(1),
            ty: t_dyn,
        });
        interns.types.insert(TypeDescriptor {
            id: t_rc_inner_dyn,
            name: Some(s_rc_inner),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                args: vec![t_dyn],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc_inner,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_strong),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_value),
                            ty: t_dyn,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::unsized_layout(4, align8),
            js: rc_inner_js,
        });
        interns.types.insert(TypeDescriptor {
            id: t_raw_rc_inner_dyn,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_rc_inner_dyn,
                mutable: false,
            },
            layout: LayoutFacts::sized(16, align8),
            js: JsFacts {
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::FatDyn),
                ..JsFacts::plain(t_raw_rc_inner_dyn)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_rc_dyn,
            name: Some(s_rc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 101,
                },
                args: vec![t_dyn],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: t_raw_rc_inner_dyn,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_phantom),
                            ty: t_unit,
                            offset: 16,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_alloc),
                            ty: t_unit,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, align8),
            js: make_indirect(t_rc_dyn),
        });
        interns.types.insert(TypeDescriptor {
            id: t_pin_rc_dyn,
            name: Some(s_pin),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 102,
                },
                args: vec![t_rc_dyn],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_pin,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: t_rc_dyn,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, align8),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: mires_object::jir::FieldIdx(0),
                    ty: t_rc_dyn,
                }),
                peeled: t_rc_dyn,
                ..make_indirect(t_pin_rc_dyn)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_raw_dyn,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_dyn,
                mutable: true,
            },
            layout: LayoutFacts::sized(16, align8),
            js: JsFacts {
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::FatDyn),
                ..JsFacts::plain(t_raw_dyn)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_box_custom_dyn,
            name: Some(s_box_custom),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 103,
                },
                args: vec![t_dyn, t_u32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box_custom,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: t_raw_dyn,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_alloc),
                            ty: t_u32,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(24, align8),
            js: make_indirect(t_box_custom_dyn),
        });

        let lower_virtual = |recv_ty: TypeId| -> String {
            let func = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 7,
                        local_hash: 99,
                    },
                    instantiation: 0,
                },
                sig: Signature {
                    arguments: vec![recv_ty, t_u32],
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
                values: IndexVec::from(vec![
                    ValueDef {
                        ty: recv_ty,
                        carrier: Carrier::Baseline,
                        origin: OriginId(0),
                    },
                    ValueDef {
                        ty: t_u32,
                        carrier: Carrier::Baseline,
                        origin: OriginId(0),
                    },
                    ValueDef {
                        ty: t_u32,
                        carrier: Carrier::Baseline,
                        origin: OriginId(0),
                    },
                ]),
                cells: IndexVec::new(),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![ValueId(0), ValueId(1)],
                    plain_ops: vec![Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Virtual {
                                slot: 3,
                                receiver: t_dyn,
                            },
                            semantic: CallSemantic::Ordinary,
                            args: vec![ValueId(0), ValueId(1)],
                            track_caller: CallerLocation::None,
                        },
                    }],
                    term: RTerm::Return(Some(ValueId(2))),
                }]),
            };
            let opts = Opts::for_profile(Profile::Dev);
            let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
            let summary = ItemSummary::synthetic_available(JsName::from("dispatch"), None);
            let mut cx = JsCx::for_test(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig::default(),
            );
            let op = &func.blocks[mires_jir_ssa::repr::RBlockId(0)].plain_ops[0];
            let Lowered::Value(stmts, expr) = cx.lower_call_like(op).expect("virtual call lowers")
            else {
                panic!("expected Lowered::Value");
            };
            let mut out = String::new();
            for s in stmts {
                out.push_str(&jsast::stmt_to_string(&s));
                out.push('\n');
            }
            out.push_str(&jsast::expr_to_string(&expr));
            out
        };

        let rc_js = lower_virtual(t_rc_dyn);
        assert!(
            rc_js.contains(".ptr")
                && rc_js.contains(".$m[3](")
                && rc_js.contains("ptr: ")
                && rc_js.contains(".$p")
                && !rc_js.contains("__rt.unref("),
            "Rc<dyn Trait> must unwrap `ptr` fat pointer without __rt.unref: {rc_js}"
        );

        let pin_rc_js = lower_virtual(t_pin_rc_dyn);
        assert_eq!(
            pin_rc_js, rc_js,
            "Pin<Rc<dyn Trait>> must peel transparently and unwrap `Rc<dyn Trait>` identically"
        );

        let box_custom_js = lower_virtual(t_box_custom_dyn);
        assert!(
            box_custom_js.contains(".ptr")
                && box_custom_js.contains(".$m[3](")
                && box_custom_js.contains("__rt.unref(")
                && box_custom_js.contains("alloc: "),
            "Box<dyn Trait, CustomAlloc> must unwrap `ptr` with __rt.unref and preserve `alloc`: {box_custom_js}"
        );
    }
}
