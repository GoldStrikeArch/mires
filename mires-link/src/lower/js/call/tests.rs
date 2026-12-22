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
            principal: Some(principal),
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
        principal,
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
            principal: Some(principal),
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
            principal: Some(fn_trait),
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
            trait_ref: Some(fn_trait),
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
        pics.get(&fn_trait).map(Vec::len),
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
