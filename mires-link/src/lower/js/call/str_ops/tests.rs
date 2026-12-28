use super::encode_utf8::is_core_encode_utf8_raw_link_name;
use super::from_utf8::{
    is_core_str_from_utf8_link_name, is_core_str_run_utf8_validation_link_name,
};
use super::*;
use mires_jir_ssa::repr::{CellId, Op, OpKind, Proj, Root, ValueId};
use mires_jsast::jsast;
use mires_object::jir::semantic::{
    CallSemantic, CastKind, ConstTree, DropGlue, ItemId, StandardOperation,
};
use mires_object::jir::types::{TypeId, TypeKind};

use mires_jir_ssa::repr::{
    BlockTarget, Carrier, CellDef, Func, RBlock, RBlockId, RCallee, RTerm, ValueDef,
};
use mires_object::index_vec::IndexVec;
use mires_object::item::{ItemSummary, JsName};
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AbiSignature, Body, BodySemantic, DefinitionId, FnBody, Signature,
};
use mires_object::jir::types::{
    FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, PointerForm, TypeDescriptor,
    VariantDescriptor,
};

use crate::analysis::byte_views::ByteViewPlan;
use crate::lower::js::{host, unsize};
use crate::lower::LowerInput;
use crate::opts::{OptimizerConfig, Opts, Profile};

fn mk_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
    let tid = TypeId(id);
    let int = match kind {
        TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
        _ => None,
    };
    let byte_element = matches!(
        kind,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8
        }
    );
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
            byte_element,
            shape: match int {
                Some(i) => mires_object::jir::types::JsShape::Int(i),
                None => mires_object::jir::types::JsShape::Plain,
            },
            is_freeze: false,
        },
    }
}

fn mk_op(result: Option<ValueId>, kind: OpKind) -> Op {
    Op {
        result,
        kind,
        origin: OriginId(0),
    }
}

fn mk_item(local_hash: u64) -> ItemId {
    ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash,
        },
        instantiation: 1,
    }
}

fn mk_entry(name: &str, params: usize, is_core: bool) -> host::ItemEntry {
    host::ItemEntry {
        name: name.to_owned(),
        params: Some(params),
        result: None,
        arguments: Vec::new(),
        caller_location: false,
        caller_location_def: None,
        is_core,
        is_zst_closure_receiver: false,
        standard: None,
    }
}

fn lower_test_func(interns: &Interns, func: &Func, items: &host::ItemIndex) -> String {
    let body = Body::Function(FnBody {
        item: func.item,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
        signature: func.sig.clone(),
    });
    let summary = ItemSummary::synthetic_available(JsName::from("test_fn"), None);
    let js_name = JsName::new("test_fn".to_owned());
    let opts = Opts::default()
        .with_optimizer(OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
    let vtables = unsize::VtableIndex::new();
    let _plans_1 = crate::lower::WholeProgramPlans {
        items,
        drop_glue: host::EMPTY_DROP_GLUE,
        vtables: &vtables,
        byte_views: ByteViewPlan::ProxyFreeElideScalar,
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
fn link_name_auth_accepts_core_and_rejects_spoofs() {
    assert!(is_core_encode_utf8_raw_link_name(
        "core$char$methods$encode_utf8_raw$h0123456789abcdef"
    ));
    assert!(is_core_encode_utf8_raw_link_name(
        "core$char$methods$encode_utf8_raw_unchecked$hfedcba9876543210"
    ));
    assert!(is_core_encode_utf8_raw_link_name(
        "core$char$methods$impl_encode_utf8$h0123456789abcdef"
    ));
    assert!(is_core_encode_utf8_raw_link_name(
        "core$char$methods$impl_0_encode_utf8$h0123456789abcdef$n1"
    ));
    assert!(!is_core_encode_utf8_raw_link_name(
        "core$char$methods$impl_0encode_utf8$h0123456789abcdef"
    ));
    assert!(!is_core_encode_utf8_raw_link_name(
        "user$char$methods$encode_utf8_raw$h0123456789abcdef"
    ));
    assert!(!is_core_encode_utf8_raw_link_name(
        "core$char$methods$encode_utf8_raw$h1234"
    ));
    assert!(is_core_str_from_utf8_link_name(
        "core$str$converts$from_utf8$h0123456789abcdef"
    ));
    assert!(!is_core_str_from_utf8_link_name(
        "mycrate$str$converts$from_utf8$h0123456789abcdef"
    ));
    assert!(is_core_str_run_utf8_validation_link_name(
        "core$str$validations$run_utf8_validation$h0123456789abcdef"
    ));
}

#[test]
fn folds_const_encode_utf8_raw_ends_with_and_elides_dead_scratch_array() {
    let mut interns = Interns::new();
    let enc_sym = interns.intern_str("core$char$methods$encode_utf8_raw$h0123456789abcdef");
    let ew_sym = interns.intern_str("core$str$bstr_ends_with$h0123456789abcdef");

    let bool_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let char_ty = TypeId(3);
    let str_ty = TypeId(4);
    let ref_str_ty = TypeId(5);
    let arr4_ty = TypeId(6);
    let mut_arr4_ty = TypeId(7);
    let slice_u8_ty = TypeId(8);
    let mut_slice_u8_ty = TypeId(9);

    interns.types.insert(mk_desc(1, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(mk_desc(3, TypeKind::Char, 4, false));
    let mut str_desc = mk_desc(4, TypeKind::Str, 0, false);
    str_desc.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    interns.types.insert(str_desc);
    let mut ref_str_desc = mk_desc(
        5,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        8,
        false,
    );
    ref_str_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(ref_str_desc);
    interns.types.insert(mk_desc(
        6,
        TypeKind::Array {
            element: u8_ty,
            length: 4,
        },
        4,
        true,
    ));
    let mut mut_arr4_desc = mk_desc(
        7,
        TypeKind::Reference {
            pointee: arr4_ty,
            mutable: true,
        },
        4,
        false,
    );
    mut_arr4_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(mut_arr4_desc);
    let mut slice_u8_desc = mk_desc(8, TypeKind::Slice(u8_ty), 0, false);
    slice_u8_desc.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    interns.types.insert(slice_u8_desc);
    let mut mut_slice_desc = mk_desc(
        9,
        TypeKind::Reference {
            pointee: slice_u8_ty,
            mutable: true,
        },
        8,
        false,
    );
    mut_slice_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(mut_slice_desc);

    let v = |ty| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let cell = CellId(0);
    let enc_item = mk_item(1);
    let ew_item = mk_item(2);
    let func = Func {
        item: mk_item(10),
        sig: Signature {
            arguments: vec![ref_str_ty],
            result: bool_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::from(vec![CellDef {
            ty: arr4_ty,
            boxed: false,
            origin: OriginId(0),
        }]),
        values: IndexVec::from(vec![
            v(ref_str_ty),      // v0: s: &str
            v(arr4_ty),         // v1: [0u8; 4]
            v(char_ty),         // v2: '\n'
            v(mut_arr4_ty),     // v3: &mut buf
            v(mut_slice_u8_ty), // v4: &mut [u8]
            v(mut_slice_u8_ty), // v5: encode_utf8_raw('\n', v4)
            v(ref_str_ty),      // v6: transmute to &str
            v(bool_ty),         // v7: s.ends_with(v6)
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                mk_op(None, OpKind::CellAlloc(cell)),
                mk_op(
                    Some(ValueId(1)),
                    OpKind::Const(ConstTree::Slice(vec![
                        ConstTree::Scalar {
                            bits: 0,
                            width: mires_object::jir::types::IntWidth::W8
                        };
                        4
                    ])),
                ),
                mk_op(
                    None,
                    OpKind::CellStore {
                        cell,
                        v: ValueId(1),
                    },
                ),
                mk_op(
                    Some(ValueId(2)),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 10,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ),
                mk_op(
                    Some(ValueId(3)),
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path: Vec::new(),
                        mutable: true,
                    },
                ),
                mk_op(
                    Some(ValueId(4)),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(3),
                        from: mut_arr4_ty,
                        to: mut_slice_u8_ty,
                    },
                ),
                mk_op(
                    Some(ValueId(5)),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: enc_item,
                            link_name: enc_sym,
                        },
                        args: vec![ValueId(2), ValueId(4)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                mk_op(
                    Some(ValueId(6)),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(5),
                        from: mut_slice_u8_ty,
                        to: ref_str_ty,
                    },
                ),
                mk_op(
                    Some(ValueId(7)),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ew_item,
                            link_name: ew_sym,
                        },
                        args: vec![ValueId(0), ValueId(6)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::BstrEndsWith),
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(7))),
        }]),
    };

    let mut items = host::ItemIndex::new();
    items.insert(
        enc_item,
        mk_entry(
            "core$char$methods$encode_utf8_raw$h0123456789abcdef",
            2,
            true,
        ),
    );
    let js = lower_test_func(&interns, &func, &items);
    assert!(
        js.contains("charCodeAt(") && js.contains("=== 10"),
        "expected charCodeAt(len - 1) === 10:\n{js}"
    );
    assert!(
        !js.contains("encode_utf8_raw") && !js.contains("new Array(4)") && !js.contains("bstr_of"),
        "expected scratch array, encode_utf8_raw call, and bstr_of to be eliminated:\n{js}"
    );
}

#[test]
fn from_utf8_emits_ascii_fast_path_for_core_and_rejects_spoof() {
    let mut interns = Interns::new();
    let ok_name = interns.intern_str("Ok");
    let err_name = interns.intern_str("Err");
    let f0_name = interns.intern_str("_0");
    let core_sym = interns.intern_str("core$str$converts$from_utf8$h0123456789abcdef");

    let u8_ty = TypeId(1);
    let slice_u8_ty = TypeId(2);
    let ref_slice_u8_ty = TypeId(3);
    let str_ty = TypeId(4);
    let ref_str_ty = TypeId(5);
    let err_ty = TypeId(6);
    let res_ty = TypeId(7);

    interns.types.insert(mk_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        false,
    ));
    let mut slice_desc = mk_desc(2, TypeKind::Slice(u8_ty), 0, false);
    slice_desc.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    interns.types.insert(slice_desc);
    let mut ref_slice_desc = mk_desc(
        3,
        TypeKind::Reference {
            pointee: slice_u8_ty,
            mutable: false,
        },
        8,
        false,
    );
    ref_slice_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(ref_slice_desc);
    let mut str_desc = mk_desc(4, TypeKind::Str, 0, false);
    str_desc.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    interns.types.insert(str_desc);
    let mut ref_str_desc = mk_desc(
        5,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        8,
        false,
    );
    ref_str_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(ref_str_desc);
    interns.types.insert(mk_desc(6, TypeKind::Bool, 1, false));
    let mut res_desc = mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 77,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    VariantDescriptor {
                        name: ok_name,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0_name),
                            ty: ref_str_ty,
                            offset: 0,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: err_name,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0_name),
                            ty: err_ty,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: Some(mires_object::jir::types::VariantIdx(0)),
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        16,
        false,
    );
    res_desc.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.types.insert(res_desc);

    let from_utf8_item = mk_item(3);
    let func = Func {
        item: mk_item(20),
        sig: Signature {
            arguments: vec![ref_slice_u8_ty],
            result: res_ty,
            abi: AbiSignature {
                parameters: 1,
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
                ty: res_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![mk_op(
                Some(ValueId(1)),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: from_utf8_item,
                        link_name: core_sym,
                    },
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            )],
            term: RTerm::Return(Some(ValueId(1))),
        }]),
    };

    // Core authenticated: emits ASCII fast-path loop + bstr_of + fallback.
    let mut items_core = host::ItemIndex::new();
    items_core.insert(
        from_utf8_item,
        mk_entry("core$str$converts$from_utf8$h0123456789abcdef", 1, true),
    );
    let js_core = lower_test_func(&interns, &func, &items_core);
    assert!(
        js_core.contains("< 128")
            && js_core.contains("__rt.bstr_of(")
            && js_core.contains("core$str$converts$from_utf8$h0123456789abcdef("),
        "expected ASCII fast-path + bstr_of + fallback:\n{js_core}"
    );

    // Non-core spoof: must NOT emit ASCII fast-path.
    let mut items_user = host::ItemIndex::new();
    items_user.insert(
        from_utf8_item,
        mk_entry("core$str$converts$from_utf8$h0123456789abcdef", 1, false),
    );
    let js_user = lower_test_func(&interns, &func, &items_user);
    assert!(
        !js_user.contains("< 128") && !js_user.contains("__rt.bstr_of("),
        "non-core spoof must not get from_utf8 fast path:\n{js_user}"
    );
}

#[test]
fn guarded_starts_with_and_ends_with_emit_first_last_charcode_check() {
    let sw = guarded_str_affix(true, jsast::id("s"), "mailto:", None);
    assert_eq!(
        jsast::expr_to_string(&sw),
        "s.charCodeAt(0) === 109 && s.startsWith(\"mailto:\")"
    );
    let ew = guarded_str_affix(false, jsast::id("s"), "</p>\n", None);
    assert_eq!(
        jsast::expr_to_string(&ew),
        "s.charCodeAt(s.length - 1) === 10 && s.endsWith(\"</p>\\n\")"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end JIR fixture for RawView encode_utf8_raw folding and StrSliceUnchecked"
)]
fn v7_track_7a_encode_utf8_raw_view_folding_and_unchecked_bstr_sub() {
    use mires_jir_ssa::repr::{OpKind, Proj, Root};
    use mires_object::jir::semantic::{CallSemantic, CastKind, ConstTree, StandardOperation};

    let mut interns = Interns::new();
    let u8_ty = TypeId(1);
    let arr4_u8_ty = TypeId(2);
    let slice_u8_ty = TypeId(3);
    let ref_slice_u8_ty = TypeId(4);
    let raw_arr4_ty = TypeId(5);
    let raw_slice_u8_ty = TypeId(6);
    let char_ty = TypeId(7);
    let str_ty = TypeId(8);
    let ref_str_ty = TypeId(9);
    let bool_ty = TypeId(10);
    let usize_ty = TypeId(11);
    let mut_ref_str_ty = TypeId(12);

    interns.types.insert(mk_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Array {
            element: u8_ty,
            length: 4,
        },
        4,
        true,
    ));
    let mut slice_desc = mk_desc(3, TypeKind::Slice(u8_ty), 0, false);
    slice_desc.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    interns.types.insert(slice_desc);
    let mut ref_slice_desc = mk_desc(
        4,
        TypeKind::Reference {
            pointee: slice_u8_ty,
            mutable: true,
        },
        8,
        false,
    );
    ref_slice_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(ref_slice_desc);
    interns.types.insert(mk_desc(
        5,
        TypeKind::RawPointer {
            pointee: arr4_u8_ty,
            mutable: true,
        },
        4,
        false,
    ));
    let mut raw_slice_desc = mk_desc(
        6,
        TypeKind::RawPointer {
            pointee: slice_u8_ty,
            mutable: true,
        },
        8,
        false,
    );
    raw_slice_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(raw_slice_desc);
    interns.types.insert(mk_desc(7, TypeKind::Char, 4, false));
    let mut str_desc = mk_desc(8, TypeKind::Str, 0, false);
    str_desc.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    interns.types.insert(str_desc);
    let mut ref_str_desc = mk_desc(
        9,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        8,
        false,
    );
    ref_str_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(ref_str_desc);
    let mut mut_ref_str_desc = mk_desc(
        12,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: true,
        },
        8,
        false,
    );
    mut_ref_str_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(mut_ref_str_desc);
    interns.types.insert(mk_desc(10, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        11,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));

    let encode_sym = interns.intern_str("core$char$methods$encode_utf8_raw$h0123456789abcdef");
    let ends_sym = interns.intern_str("core$slice$ends_with$h0123456789abcdef");
    let sub_sym = interns.intern_str("core$str$get_unchecked$h0123456789abcdef");
    let encode_item = mk_item(101);
    let ends_item = mk_item(102);
    let sub_item = mk_item(103);

    // Build:
    // v0: &str param
    // v1 = Const(0u8), v2 = Repeat(v1, 4) [SSA scratch], v3 = RawView(Value(v2), []) -> *mut [u8; 4]
    // v4 = Cast(PointerCoercion, v3 -> *mut [u8]), v5 = BorrowView(Value(v4), [Deref]) -> &mut/[u8]
    // v6 = Const('\n'), v7 = encode_utf8_raw(v6, v5) -> &str
    // v8 = RawView(Value(v7), [Deref]), v9 = Cast(PtrToPtr, v8 -> *const [u8]), v10 = BorrowView(Value(v9), [Deref]) -> &[u8]
    // v11 = Cast(Transmute, v0 -> &[u8]) (str::as_bytes)
    // v12 = slice::ends_with(v11, v10) -> bool
    let mut values = Vec::new();
    let mut push_val = |ty: TypeId| {
        let id = ValueId(values.len() as u32);
        values.push(ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        id
    };
    let v0 = push_val(ref_str_ty);
    let v1 = push_val(u8_ty);
    let v2 = push_val(arr4_u8_ty);
    let v3 = push_val(raw_arr4_ty);
    let v4 = push_val(ref_slice_u8_ty);
    let v5 = push_val(ref_slice_u8_ty);
    let v6 = push_val(char_ty);
    let v7 = push_val(mut_ref_str_ty);
    let v8 = push_val(raw_slice_u8_ty);
    let v9 = push_val(raw_slice_u8_ty);
    let v10 = push_val(ref_str_ty);
    let v11 = push_val(bool_ty);

    let func = Func {
        item: mk_item(200),
        sig: Signature {
            arguments: vec![ref_str_ty],
            result: bool_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(values),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![v0],
            plain_ops: vec![
                mk_op(
                    Some(v1),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: mires_object::jir::types::IntWidth::W8,
                    }),
                ),
                mk_op(Some(v2), OpKind::Repeat { v: v1, count: 4 }),
                mk_op(
                    Some(v3),
                    OpKind::BorrowView {
                        root: Root::Value(v2),
                        path: vec![],
                        mutable: true,
                    },
                ),
                mk_op(
                    Some(v4),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: v3,
                        from: raw_arr4_ty,
                        to: ref_slice_u8_ty,
                    },
                ),
                mk_op(Some(v5), OpKind::Copy(v4)),
                mk_op(
                    Some(v6),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 10,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ),
                mk_op(
                    Some(v7),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: encode_item,
                            link_name: encode_sym,
                        },
                        args: vec![v6, v5],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                mk_op(
                    Some(v8),
                    OpKind::RawView {
                        root: Root::Value(v7),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                ),
                mk_op(
                    Some(v9),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: v8,
                        from: raw_slice_u8_ty,
                        to: raw_slice_u8_ty,
                    },
                ),
                mk_op(
                    Some(v10),
                    OpKind::BorrowView {
                        root: Root::Value(v9),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                ),
                mk_op(
                    Some(v11),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ends_item,
                            link_name: ends_sym,
                        },
                        args: vec![v0, v10],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::BstrEndsWith),
                    },
                ),
            ],
            term: RTerm::Return(Some(v11)),
        }]),
    };

    let lower_bstr_func = |f: &Func, items: &host::ItemIndex| -> String {
        let body = Body::Function(FnBody {
            item: f.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: f.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from("test_fn"), None);
        let js_name = JsName::new("test_fn".to_owned());
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let vtables = unsize::VtableIndex::new();
        let _plans_2 = crate::lower::WholeProgramPlans {
            items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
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
            plans: &_plans_2,
            ascii: None,
        };
        let verified = f
            .clone()
            .into_verified::<crate::jir::repr::AnyStage>(input.table)
            .expect("valid test func");
        jsast::stmt_to_string(
            &crate::lower::lower_func_probe(&input, &verified)
                .expect("lower")
                .decl,
        )
    };

    let mut items = host::ItemIndex::new();
    items.insert(
        encode_item,
        mk_entry(
            "core$char$methods$encode_utf8_raw$h0123456789abcdef",
            2,
            true,
        ),
    );
    items.insert(
        ends_item,
        mk_entry("core$slice$ends_with$h0123456789abcdef", 2, true),
    );
    let js = lower_bstr_func(&func, &items);
    assert!(
        !js.contains("encode_utf8_raw")
            && !js.contains("__rt.bstr_of(")
            && js.contains("charCodeAt("),
        "expected encode_utf8_raw through RawView to fold to charCodeAt:\n{js}"
    );

    // Verify StrSliceUnchecked emits `__rt.bstr_sub(s, start, end)` under optimized bstr.
    let sub_func = Func {
        item: mk_item(201),
        sig: Signature {
            arguments: vec![ref_str_ty, usize_ty, usize_ty],
            result: ref_str_ty,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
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
                ty: usize_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: ref_str_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2)],
            plain_ops: vec![mk_op(
                Some(ValueId(3)),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: sub_item,
                        link_name: sub_sym,
                    },
                    args: vec![ValueId(0), ValueId(1), ValueId(2)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrSliceUnchecked),
                },
            )],
            term: RTerm::Return(Some(ValueId(3))),
        }]),
    };
    let sub_js = lower_bstr_func(&sub_func, &items);
    assert!(
        sub_js.contains("__rt.bstr_sub("),
        "StrSliceUnchecked under optimized bstr should emit __rt.bstr_sub:\n{sub_js}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "multi-block JIR fixture for cross-block inlined encode_utf8 slice view folding"
)]
fn v7_track_7a_cross_block_inlined_encode_utf8_slice_view_folds() {
    let mut interns = Interns::new();
    let (u8_ty, arr4_ty, slice_u8_ty, mut_slice_ty) = (TypeId(1), TypeId(2), TypeId(3), TypeId(4));
    let (mut_arr4_ty, raw_mut_slice_ty, raw_mut_u8_ty) = (TypeId(5), TypeId(6), TypeId(7));
    let (str_ty, ref_str_ty, mut_str_ty, bool_ty, usize_ty) =
        (TypeId(8), TypeId(9), TypeId(10), TypeId(11), TypeId(12));
    interns.types.insert(mk_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Array {
            element: u8_ty,
            length: 4,
        },
        4,
        true,
    ));
    let mut sd = mk_desc(3, TypeKind::Slice(u8_ty), 0, false);
    sd.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    interns.types.insert(sd);
    let mut msd = mk_desc(
        4,
        TypeKind::Reference {
            pointee: slice_u8_ty,
            mutable: true,
        },
        8,
        false,
    );
    msd.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(msd);
    let mut mad = mk_desc(
        5,
        TypeKind::Reference {
            pointee: arr4_ty,
            mutable: true,
        },
        4,
        false,
    );
    mad.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(mad);
    let mut rmsd = mk_desc(
        6,
        TypeKind::RawPointer {
            pointee: slice_u8_ty,
            mutable: true,
        },
        8,
        false,
    );
    rmsd.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(rmsd);
    let mut rmud = mk_desc(
        7,
        TypeKind::RawPointer {
            pointee: u8_ty,
            mutable: true,
        },
        4,
        false,
    );
    rmud.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(rmud);
    let mut strd = mk_desc(8, TypeKind::Str, 0, false);
    strd.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    interns.types.insert(strd);
    let mut rsd = mk_desc(
        9,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        8,
        false,
    );
    rsd.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(rsd);
    let mut mutsd = mk_desc(
        10,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: true,
        },
        8,
        false,
    );
    mutsd.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(mutsd);
    interns.types.insert(mk_desc(11, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        12,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));

    let ends_item = mk_item(31);
    let ends_sym = interns.intern_str("core$str$ends_with_bstr$h0123456789abcdef");
    let assume_sym = interns.intern_str("assume");
    let v = |ty| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let func = Func {
        item: mk_item(300),
        sig: Signature {
            arguments: vec![ref_str_ty],
            result: bool_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::from(vec![CellDef {
            ty: bool_ty,
            boxed: false,
            origin: OriginId(0),
        }]),
        values: IndexVec::from(vec![
            v(ref_str_ty),
            v(u8_ty),
            v(arr4_ty),
            v(mut_arr4_ty),
            v(mut_slice_ty),
            v(raw_mut_slice_ty),
            v(raw_mut_u8_ty),
            v(u8_ty),
            v(bool_ty),
            v(raw_mut_slice_ty),
            v(raw_mut_u8_ty),
            v(usize_ty),
            v(raw_mut_slice_ty),
            v(mut_str_ty),
            v(ref_str_ty),
            v(ref_str_ty),
            v(bool_ty),
        ]),
        blocks: IndexVec::from(vec![
            RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    mk_op(None, OpKind::CellAlloc(CellId(0))),
                    mk_op(
                        Some(ValueId(1)),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 0,
                            width: mires_object::jir::types::IntWidth::W8,
                        }),
                    ),
                    mk_op(
                        Some(ValueId(2)),
                        OpKind::Repeat {
                            v: ValueId(1),
                            count: 4,
                        },
                    ),
                    mk_op(
                        Some(ValueId(3)),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(2)),
                            path: vec![],
                            mutable: true,
                        },
                    ),
                    mk_op(
                        Some(ValueId(4)),
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: ValueId(3),
                            from: mut_arr4_ty,
                            to: mut_slice_ty,
                        },
                    ),
                    mk_op(
                        Some(ValueId(5)),
                        OpKind::RawView {
                            root: Root::Value(ValueId(4)),
                            path: vec![Proj::Deref],
                            mutable: true,
                        },
                    ),
                    mk_op(
                        Some(ValueId(6)),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(5),
                            from: raw_mut_slice_ty,
                            to: raw_mut_u8_ty,
                        },
                    ),
                    mk_op(
                        Some(ValueId(7)),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 10,
                            width: mires_object::jir::types::IntWidth::W8,
                        }),
                    ),
                    mk_op(
                        None,
                        OpKind::StoreThrough {
                            ptr: ValueId(6),
                            v: ValueId(7),
                        },
                    ),
                ],
                term: RTerm::Goto(BlockTarget::bare(RBlockId(1))),
            },
            RBlock {
                params: vec![],
                plain_ops: vec![
                    mk_op(
                        Some(ValueId(8)),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 1,
                            width: mires_object::jir::types::IntWidth::W8,
                        }),
                    ),
                    mk_op(
                        None,
                        OpKind::Intrinsic {
                            name: assume_sym,
                            types: vec![],
                            args: vec![ValueId(8)],
                            fallback: None,
                            track_caller: CallerLocation::None,
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::Drop {
                            root: Root::Cell(CellId(0)),
                            path: vec![],
                            glue: DropGlue::None,
                        },
                    ),
                    mk_op(
                        Some(ValueId(9)),
                        OpKind::RawView {
                            root: Root::Value(ValueId(4)),
                            path: vec![Proj::Deref],
                            mutable: true,
                        },
                    ),
                    mk_op(
                        Some(ValueId(10)),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(9),
                            from: raw_mut_slice_ty,
                            to: raw_mut_u8_ty,
                        },
                    ),
                    mk_op(
                        Some(ValueId(11)),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 1,
                            width: mires_object::jir::types::IntWidth::W32,
                        }),
                    ),
                    mk_op(
                        Some(ValueId(12)),
                        OpKind::SliceView {
                            ptr: ValueId(10),
                            len: ValueId(11),
                        },
                    ),
                    mk_op(
                        Some(ValueId(13)),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(12),
                            from: raw_mut_slice_ty,
                            to: mut_str_ty,
                        },
                    ),
                    mk_op(
                        Some(ValueId(14)),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(13)),
                            path: vec![Proj::Deref],
                            mutable: false,
                        },
                    ),
                ],
                term: RTerm::Goto(BlockTarget::new(RBlockId(2), vec![ValueId(14)])),
            },
            RBlock {
                params: vec![ValueId(15)],
                plain_ops: vec![mk_op(
                    Some(ValueId(16)),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ends_item,
                            link_name: ends_sym,
                        },
                        args: vec![ValueId(0), ValueId(15)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::BstrEndsWith),
                    },
                )],
                term: RTerm::Return(Some(ValueId(16))),
            },
        ]),
    };
    let js = lower_test_func(&interns, &func, &host::ItemIndex::new());
    assert!(
        !js.contains(".endsWith(") && !js.contains("__rt.sfp(") && js.contains("charCodeAt("),
        "expected cross-block inlined encode_utf8 + single-pred block param to fold to charCodeAt:\n{js}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end JIR fixture testing constant char::encode_utf8 folding for opaque &str calls and mutation guard"
)]
fn folds_const_encode_utf8_immutable_str_reborrow_to_literal_for_opaque_call() {
    use mires_object::jir::types::IntWidth;

    let mut interns = Interns::new();
    let enc_sym = interns.intern_str("core$char$methods$encode_utf8$h0123456789abcdef");
    let sink_sym = interns.intern_str("user$sink$h0123456789abcdef");
    let mut_sym = interns.intern_str("user$mutate$h0123456789abcdef");

    let unit_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let char_ty = TypeId(3);
    let str_ty = TypeId(4);
    let ref_str_ty = TypeId(5);
    let mut_str_ty = TypeId(6);
    let arr4_ty = TypeId(7);
    let mut_arr4_ty = TypeId(8);
    let slice_u8_ty = TypeId(9);
    let mut_slice_u8_ty = TypeId(10);

    let ins = |interns: &mut Interns, id: TypeId, kind: TypeKind, bytes: u64| {
        let is_indirect = matches!(kind, TypeKind::Array { .. });
        let mut d = mk_desc(id.0, kind, bytes, is_indirect);
        if is_indirect {
            d.js.needs_clone = true;
        }
        if matches!(
            d.kind,
            TypeKind::Integer {
                width: IntWidth::W8,
                ..
            }
        ) {
            d.js.byte_element = true;
        }
        if matches!(
            d.kind,
            TypeKind::Reference {
                pointee,
                mutable: true,
            } if pointee == str_ty || pointee == slice_u8_ty
        ) {
            d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        } else if matches!(
            d.kind,
            TypeKind::Reference {
                pointee,
                mutable: false,
            } if pointee == str_ty
        ) || matches!(
            d.kind,
            TypeKind::Reference {
                pointee,
                mutable: true,
            } if pointee == arr4_ty
        ) {
            d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        }
        interns.types.insert(d);
    };
    ins(&mut interns, unit_ty, TypeKind::Tuple(Vec::new()), 0);
    ins(
        &mut interns,
        u8_ty,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
    );
    ins(&mut interns, char_ty, TypeKind::Char, 4);
    ins(&mut interns, str_ty, TypeKind::Str, 0);
    ins(
        &mut interns,
        ref_str_ty,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        8,
    );
    ins(
        &mut interns,
        mut_str_ty,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: true,
        },
        8,
    );
    ins(
        &mut interns,
        arr4_ty,
        TypeKind::Array {
            element: u8_ty,
            length: 4,
        },
        4,
    );
    ins(
        &mut interns,
        mut_arr4_ty,
        TypeKind::Reference {
            pointee: arr4_ty,
            mutable: true,
        },
        4,
    );
    ins(&mut interns, slice_u8_ty, TypeKind::Slice(u8_ty), 0);
    ins(
        &mut interns,
        mut_slice_u8_ty,
        TypeKind::Reference {
            pointee: slice_u8_ty,
            mutable: true,
        },
        8,
    );

    let enc_item = ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: 11,
        },
        instantiation: 0,
    };
    let sink_item = ItemId {
        definition: DefinitionId {
            crate_id: 3,
            local_hash: 12,
        },
        instantiation: 0,
    };
    let mut_item = ItemId {
        definition: DefinitionId {
            crate_id: 3,
            local_hash: 13,
        },
        instantiation: 0,
    };

    let mk_op = |result: Option<ValueId>, kind: OpKind| Op {
        result,
        origin: OriginId(0),
        kind,
    };
    let v = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };

    // Case 1: `let mut buf = [0u8; 4]; let m = '/'.encode_utf8(&mut buf); sink(&*m)` -> `sink("/")`.
    let func_ok = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 99,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: Vec::new(),
            result: unit_ty,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::from(vec![CellDef {
            ty: arr4_ty,
            origin: OriginId(0),
            boxed: false,
        }]),
        values: IndexVec::from(vec![
            v(u8_ty),           // 0: 0u8
            v(arr4_ty),         // 1: [0u8; 4]
            v(char_ty),         // 2: '/'
            v(mut_arr4_ty),     // 3: &mut buf
            v(mut_slice_u8_ty), // 4: &mut buf[..]
            v(mut_str_ty),      // 5: encode_utf8('/', &mut buf)
            v(ref_str_ty),      // 6: &*v5
            v(unit_ty),         // 7: sink(v6)
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: Vec::new(),
            plain_ops: vec![
                mk_op(None, OpKind::CellAlloc(CellId(0))),
                mk_op(
                    Some(ValueId(0)),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: mires_object::jir::types::IntWidth::W8,
                    }),
                ),
                mk_op(
                    Some(ValueId(1)),
                    OpKind::Repeat {
                        v: ValueId(0),
                        count: 4,
                    },
                ),
                mk_op(
                    None,
                    OpKind::CellStore {
                        cell: CellId(0),
                        v: ValueId(1),
                    },
                ),
                mk_op(
                    Some(ValueId(2)),
                    OpKind::Const(ConstTree::Scalar {
                        bits: u128::from(b'/'),
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ),
                mk_op(
                    Some(ValueId(3)),
                    OpKind::BorrowView {
                        root: Root::Cell(CellId(0)),
                        path: Vec::new(),
                        mutable: true,
                    },
                ),
                mk_op(
                    Some(ValueId(4)),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(3),
                        from: mut_arr4_ty,
                        to: mut_slice_u8_ty,
                    },
                ),
                mk_op(
                    Some(ValueId(5)),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: enc_item,
                            link_name: enc_sym,
                        },
                        args: vec![ValueId(2), ValueId(4)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                mk_op(
                    Some(ValueId(6)),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(5)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                ),
                mk_op(
                    Some(ValueId(7)),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: sink_item,
                            link_name: sink_sym,
                        },
                        args: vec![ValueId(6)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };

    let mut items = host::ItemIndex::new();
    items.insert(
        enc_item,
        mk_entry("core$char$methods$encode_utf8$h0123456789abcdef", 2, true),
    );
    items.insert(sink_item, mk_entry("user$sink$h0123456789abcdef", 1, false));
    items.insert(
        mut_item,
        mk_entry("user$mutate$h0123456789abcdef", 1, false),
    );

    let js_ok = lower_test_func(&interns, &func_ok, &items);
    assert!(
        js_ok.contains("\"/\"")
            && !js_ok.contains("encode_utf8")
            && !js_ok.contains("new Array(4)")
            && !js_ok.contains("bytes_str")
            && !js_ok.contains("bstr_of"),
        "expected dead scratch + encode_utf8 + bytes_str/bstr_of to fold directly to \"/\":\n{js_ok}"
    );

    // Case 2 (negative): mutating `v5` before `&*v5` MUST NOT fold to `"/"`.
    let mut func_mut = func_ok;
    func_mut.values.push(v(unit_ty)); // ValueId(8)
    func_mut.blocks[RBlockId(0)].plain_ops.insert(
        8,
        mk_op(
            Some(ValueId(8)),
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mut_item,
                    link_name: mut_sym,
                },
                args: vec![ValueId(5)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        ),
    );
    let js_mut = lower_test_func(&interns, &func_mut, &items);
    assert!(
        !js_mut.contains("user$sink$h0123456789abcdef(\"/\")")
            && (js_mut.contains("bytes_str") || js_mut.contains("bstr_of")),
        "mutated encode_utf8 result MUST NOT fold to constant string literal:\n{js_mut}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end JIR fixture verifying #[track_caller] const char::encode_utf8 folding and too-small buffer fail-closed guard"
)]
fn folds_tracked_const_encode_utf8_and_fails_closed_when_buffer_too_small() {
    use mires_object::jir::types::IntWidth;
    let mut interns = Interns::new();
    let u8_ty = TypeId(1);
    let arr4_ty = TypeId(2);
    let mut_arr4_ty = TypeId(3);
    let slice_u8_ty = TypeId(4);
    let mut_slice_u8_ty = TypeId(5);
    let str_ty = TypeId(6);
    let mut_str_ty = TypeId(7);
    let ref_str_ty = TypeId(8);
    let char_ty = TypeId(9);
    let unit_ty = TypeId(10);
    let arr2_ty = TypeId(11);
    let mut_arr2_ty = TypeId(12);

    let enc_sym = interns.intern_str("core$char$methods$encode_utf8$h0123456789abcdef");
    let sink_sym = interns.intern_str("user$sink$h0123456789abcdef");
    let src_file = interns.intern_str("src/url.rs");
    let site_fact = interns.intern_source_fact(mires_object::jir::origin::SourceFact {
        file: src_file,
        line: 42,
        col: 13,
    });

    let ins = |interns: &mut Interns, id: TypeId, kind: TypeKind, bytes: u64| {
        let is_indirect = matches!(kind, TypeKind::Array { .. });
        let mut d = mk_desc(id.0, kind, bytes, is_indirect);
        if is_indirect {
            d.js.needs_clone = true;
        }
        if matches!(
            d.kind,
            TypeKind::Integer {
                width: IntWidth::W8,
                ..
            }
        ) {
            d.js.byte_element = true;
        }
        if matches!(
            d.kind,
            TypeKind::Reference {
                pointee,
                mutable: true,
            } if pointee == str_ty || pointee == slice_u8_ty
        ) {
            d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        } else if matches!(
            d.kind,
            TypeKind::Reference {
                pointee,
                mutable: false,
            } if pointee == str_ty
        ) || matches!(
            d.kind,
            TypeKind::Reference {
                pointee,
                mutable: true,
            } if pointee == arr4_ty || pointee == arr2_ty
        ) {
            d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        }
        interns.types.insert(d);
    };
    ins(
        &mut interns,
        u8_ty,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
    );
    ins(
        &mut interns,
        arr4_ty,
        TypeKind::Array {
            element: u8_ty,
            length: 4,
        },
        4,
    );
    ins(
        &mut interns,
        arr2_ty,
        TypeKind::Array {
            element: u8_ty,
            length: 2,
        },
        2,
    );
    ins(
        &mut interns,
        mut_arr4_ty,
        TypeKind::Reference {
            pointee: arr4_ty,
            mutable: true,
        },
        4,
    );
    ins(
        &mut interns,
        mut_arr2_ty,
        TypeKind::Reference {
            pointee: arr2_ty,
            mutable: true,
        },
        4,
    );
    ins(&mut interns, slice_u8_ty, TypeKind::Slice(u8_ty), 0);
    ins(
        &mut interns,
        mut_slice_u8_ty,
        TypeKind::Reference {
            pointee: slice_u8_ty,
            mutable: true,
        },
        8,
    );
    ins(&mut interns, str_ty, TypeKind::Str, 0);
    ins(
        &mut interns,
        mut_str_ty,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: true,
        },
        8,
    );
    ins(
        &mut interns,
        ref_str_ty,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        8,
    );
    ins(&mut interns, char_ty, TypeKind::Char, 4);
    ins(&mut interns, unit_ty, TypeKind::Tuple(Vec::new()), 0);
    let u32_ty = TypeId(13);
    let loc_ty = TypeId(14);
    let loc_def = DefinitionId {
        crate_id: 1,
        local_hash: 0x10C,
    };
    let loc_path = interns.intern_str("core::panic::location::Location");
    let loc_name = interns.intern_str("Location");
    let file_name = interns.intern_str("file");
    let line_name = interns.intern_str("line");
    let col_name = interns.intern_str("column");
    ins(
        &mut interns,
        u32_ty,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
    );
    let mut loc_desc = mk_desc(
        loc_ty.0,
        TypeKind::Adt {
            def: loc_def,
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: loc_name,
                fields: mires_object::index_vec::IndexVec::from(vec![
                    mires_object::jir::types::FieldDescriptor {
                        key: FieldKey::Name(file_name),
                        ty: ref_str_ty,
                        offset: 0,
                    },
                    mires_object::jir::types::FieldDescriptor {
                        key: FieldKey::Name(line_name),
                        ty: u32_ty,
                        offset: 8,
                    },
                    mires_object::jir::types::FieldDescriptor {
                        key: FieldKey::Name(col_name),
                        ty: u32_ty,
                        offset: 12,
                    },
                ]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        16,
        true,
    );
    loc_desc.name = Some(loc_path);
    loc_desc.js.needs_clone = true;
    interns.types.insert(loc_desc);

    let enc_item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 0xAA,
        },
        instantiation: 1,
    };
    let sink_item = ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: 0xBB,
        },
        instantiation: 1,
    };

    let mut items = host::ItemIndex::new();
    let mut enc_entry = mk_entry("core$char$methods$encode_utf8$h0123456789abcdef", 3, true);
    enc_entry.caller_location = true;
    enc_entry.caller_location_def = Some(loc_def);
    items.insert(enc_item, enc_entry);
    items.insert(sink_item, mk_entry("user$sink$h0123456789abcdef", 1, false));

    let v = |ty: TypeId| ValueDef {
        ty,
        origin: OriginId(0),
        carrier: Carrier::Baseline,
    };
    let mk_op = |result: Option<ValueId>, kind: OpKind| Op {
        result,
        origin: OriginId(0),
        kind,
    };

    let build_func = |ch: char,
                      buf_len: u64,
                      arr_ty: TypeId,
                      mut_arr_ty: TypeId,
                      track_caller: CallerLocation,
                      fn_is_track_caller: bool| {
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 77,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: unit_ty,
                abi: AbiSignature {
                    caller_location: fn_is_track_caller,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::from(vec![CellDef {
                ty: arr_ty,
                origin: OriginId(0),
                boxed: false,
            }]),
            values: IndexVec::from(vec![
                v(u8_ty),           // 0: 0u8
                v(arr_ty),          // 1: [0u8; buf_len]
                v(char_ty),         // 2: const ch
                v(mut_arr_ty),      // 3: &mut buf
                v(mut_slice_u8_ty), // 4: &mut buf[..]
                v(mut_str_ty),      // 5: encode_utf8(ch, &mut buf[..])
                v(ref_str_ty),      // 6: &*m
                v(unit_ty),         // 7: sink(&*m)
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: vec![
                    mk_op(None, OpKind::CellAlloc(CellId(0))),
                    mk_op(
                        Some(ValueId(0)),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 0,
                            width: mires_object::jir::types::IntWidth::W8,
                        }),
                    ),
                    mk_op(
                        Some(ValueId(1)),
                        OpKind::Repeat {
                            v: ValueId(0),
                            count: buf_len,
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::CellStore {
                            cell: CellId(0),
                            v: ValueId(1),
                        },
                    ),
                    mk_op(
                        Some(ValueId(2)),
                        OpKind::Const(ConstTree::Scalar {
                            bits: u128::from(u32::from(ch)),
                            width: mires_object::jir::types::IntWidth::W32,
                        }),
                    ),
                    mk_op(
                        Some(ValueId(3)),
                        OpKind::BorrowView {
                            root: Root::Cell(CellId(0)),
                            path: Vec::new(),
                            mutable: true,
                        },
                    ),
                    mk_op(
                        Some(ValueId(4)),
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: ValueId(3),
                            from: mut_arr_ty,
                            to: mut_slice_u8_ty,
                        },
                    ),
                    mk_op(
                        Some(ValueId(5)),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: enc_item,
                                link_name: enc_sym,
                            },
                            args: vec![ValueId(2), ValueId(4)],
                            track_caller,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    mk_op(
                        Some(ValueId(6)),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(5)),
                            path: vec![Proj::Deref],
                            mutable: false,
                        },
                    ),
                    mk_op(
                        Some(ValueId(7)),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: sink_item,
                                link_name: sink_sym,
                            },
                            args: vec![ValueId(6)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                ],
                term: RTerm::Return(None),
            }]),
        }
    };

    // 1. Tracked `CallerLocation::Site` with `[u8; 4]` folds cleanly to `"/"`.
    let func_site = build_func(
        '/',
        4,
        arr4_ty,
        mut_arr4_ty,
        CallerLocation::Site(site_fact),
        false,
    );
    let js_site = lower_test_func(&interns, &func_site, &items);
    assert!(
        js_site.contains("\"/\"")
            && !js_site.contains("encode_utf8")
            && !js_site.contains("src/url.rs"),
        "tracked CallerLocation::Site encode_utf8 on [u8; 4] must fold to \"/\":\n{js_site}"
    );

    // 2. Tracked `CallerLocation::Forward` inside a `#[track_caller]` fn also folds cleanly.
    let func_fwd = build_func('/', 4, arr4_ty, mut_arr4_ty, CallerLocation::Forward, true);
    let js_fwd = lower_test_func(&interns, &func_fwd, &items);
    assert!(
        js_fwd.contains("\"/\"") && !js_fwd.contains("encode_utf8"),
        "tracked CallerLocation::Forward encode_utf8 on [u8; 4] must fold to \"/\":\n{js_fwd}"
    );

    // 3. Adversarial: `'€'` (3 UTF-8 bytes) into `[u8; 2]` MUST NOT fold so the runtime panic
    //    and its `#[track_caller]` location are preserved verbatim.
    let func_small = build_func(
        '€',
        2,
        arr2_ty,
        mut_arr2_ty,
        CallerLocation::Site(site_fact),
        false,
    );
    let js_small = lower_test_func(&interns, &func_small, &items);
    assert!(
        js_small.contains("encode_utf8") && js_small.contains("src/url.rs"),
        "undersized buffer MUST fail closed and preserve tracked encode_utf8 panic location:\n{js_small}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests StrIsAscii and core::slice::ascii::is_ascii::runtime in HostUtf16, Bytes, FatSlice, spoof negative, and Node execution"
)]
fn str_is_ascii_and_core_slice_is_ascii_runtime_lower_and_run_in_node() {
    const RUNTIME: &str = include_str!("../../../../../../runtime/shim.js");

    let mut interns = Interns::new();
    let u8_ty = TypeId(1);
    let bool_ty = TypeId(2);
    let str_ty = TypeId(3);
    let ref_str_ty = TypeId(4);
    let slice_u8_ty = TypeId(5);
    let ref_slice_u8_ty = TypeId(6);

    interns.intern_type(mk_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        false,
    ));
    interns.intern_type(mk_desc(2, TypeKind::Bool, 1, false));
    interns.intern_type(mk_desc(3, TypeKind::Str, 0, true));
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
    interns.intern_type(ref_str_desc);
    interns.intern_type(mk_desc(5, TypeKind::Slice(u8_ty), 0, true));
    let mut ref_slice_desc = mk_desc(
        6,
        TypeKind::Reference {
            pointee: slice_u8_ty,
            mutable: false,
        },
        8,
        false,
    );
    ref_slice_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.intern_type(ref_slice_desc);

    let sym_str_ascii = interns.intern_str("core$str$impl_0_is_ascii$h0123456789abcdef");
    let sym_core_rt = interns.intern_str("core$slice$ascii$is_ascii$runtime$h0123456789abcdef");
    let item_str_ascii = mk_item(10);
    let item_core_rt = mk_item(11);
    let item_spoof_rt = mk_item(12);

    let mut items = host::ItemIndex::new();
    items.insert(
        item_str_ascii,
        mk_entry("core$str$impl_0_is_ascii$h0123456789abcdef", 1, true),
    );
    items.insert(
        item_core_rt,
        mk_entry(
            "core$slice$ascii$is_ascii$runtime$h0123456789abcdef",
            1,
            true,
        ),
    );
    items.insert(
        item_spoof_rt,
        mk_entry(
            "core$slice$ascii$is_ascii$runtime$h0123456789abcdef",
            1,
            false,
        ),
    );

    assert!(is_core_slice_is_ascii_link_name(
        "core$slice$ascii$is_ascii$runtime$h0123456789abcdef"
    ));
    assert!(is_core_slice_is_ascii_link_name(
        "core$slice$ascii$is_ascii$h0123456789abcdef"
    ));
    assert!(is_core_slice_is_ascii_link_name(
        "core$slice$ascii$is_ascii_simple$h0123456789abcdef"
    ));
    assert!(!is_core_slice_is_ascii_link_name(
        "user$slice$ascii$is_ascii$runtime$h0123456789abcdef"
    ));

    let lower_with_repr = |name: &str, func: &Func, str_repr: crate::lower::StrWireRepr| {
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let js_name = JsName::new(name.to_owned());
        let summary = ItemSummary::synthetic_available(js_name.clone(), None);
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let vtables = unsize::VtableIndex::new();
        let plans = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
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
            str_repr,
            origin_object: None,
            plans: &plans,
            ascii: None,
        };
        let verified = func
            .clone()
            .into_verified::<crate::jir::repr::AnyStage>(input.table)
            .expect("valid func");
        jsast::stmt_to_string(
            &crate::lower::lower_func_probe(&input, &verified)
                .expect("lower")
                .decl,
        )
    };

    // 1. Direct `StandardOperation::StrIsAscii` in `HostUtf16`.
    let f_str_ascii = Func {
        item: mk_item(100),
        sig: Signature {
            arguments: vec![ref_str_ty],
            result: bool_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        values: IndexVec::from(vec![
            ValueDef {
                ty: ref_str_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: bool_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![mk_op(
                Some(ValueId(1)),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_str_ascii,
                        link_name: sym_str_ascii,
                    },
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrIsAscii),
                },
            )],
            term: RTerm::Return(Some(ValueId(1))),
        }]),
    };

    // 2. MIR-inlined `s.is_ascii()` -> `Cast(&str -> &[u8])` + `core::slice::ascii::is_ascii::runtime`.
    let mk_inlined_str_ascii = |local_hash: u64, callee_item: ItemId| Func {
        item: mk_item(local_hash),
        sig: Signature {
            arguments: vec![ref_str_ty],
            result: bool_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        values: IndexVec::from(vec![
            ValueDef {
                ty: ref_str_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: ref_slice_u8_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: bool_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                mk_op(
                    Some(ValueId(1)),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(0),
                        from: ref_str_ty,
                        to: ref_slice_u8_ty,
                    },
                ),
                mk_op(
                    Some(ValueId(2)),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: callee_item,
                            link_name: sym_core_rt,
                        },
                        args: vec![ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };

    // 3. Raw `&[u8]` -> `core::slice::ascii::is_ascii::runtime`.
    let f_slice_rt = Func {
        item: mk_item(103),
        sig: Signature {
            arguments: vec![ref_slice_u8_ty],
            result: bool_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        values: IndexVec::from(vec![
            ValueDef {
                ty: ref_slice_u8_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: bool_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![mk_op(
                Some(ValueId(1)),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_core_rt,
                        link_name: sym_core_rt,
                    },
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            )],
            term: RTerm::Return(Some(ValueId(1))),
        }]),
    };

    let js_host_std = lower_with_repr(
        "str_ascii_host",
        &f_str_ascii,
        crate::lower::StrWireRepr::HostUtf16,
    );
    let js_host_rt = lower_with_repr(
        "str_ascii_rt_host",
        &mk_inlined_str_ascii(101, item_core_rt),
        crate::lower::StrWireRepr::HostUtf16,
    );
    let js_bytes_rt = lower_with_repr(
        "str_ascii_rt_bytes",
        &mk_inlined_str_ascii(101, item_core_rt),
        crate::lower::StrWireRepr::Bytes,
    );
    let js_slice_fat = lower_with_repr(
        "slice_ascii_rt_fat",
        &f_slice_rt,
        crate::lower::StrWireRepr::FatSlice,
    );
    let js_spoof = lower_with_repr(
        "str_ascii_spoof",
        &mk_inlined_str_ascii(102, item_spoof_rt),
        crate::lower::StrWireRepr::Bytes,
    );

    assert!(
        js_host_std.contains("__rt._bstr_is_ascii(") && !js_host_std.contains("is_ascii$h"),
        "HostUtf16 StrIsAscii must emit __rt._bstr_is_ascii:\n{js_host_std}"
    );
    assert!(
        js_host_rt.contains("__rt._bstr_is_ascii(")
            && !js_host_rt.contains("is_ascii$runtime")
            && !js_host_rt.contains("bstr_utf8_bytes"),
        "HostUtf16 MIR-inlined core::slice::ascii::is_ascii::runtime on &str must emit __rt._bstr_is_ascii directly:\n{js_host_rt}"
    );
    assert!(
        js_bytes_rt.contains("__rt._bstr_is_ascii(")
            && !js_bytes_rt.contains("is_ascii$runtime")
            && !js_bytes_rt.contains("bstr_bytes"),
        "Bytes MIR-inlined core::slice::ascii::is_ascii::runtime on &str must emit __rt._bstr_is_ascii directly:\n{js_bytes_rt}"
    );
    assert!(
        js_slice_fat.contains("__rt.bytes_is_ascii(") && !js_slice_fat.contains("is_ascii$runtime"),
        "FatSlice core::slice::ascii::is_ascii::runtime on &[u8] must emit __rt.bytes_is_ascii:\n{js_slice_fat}"
    );
    assert!(
        js_spoof.contains("core$slice$ascii$is_ascii$runtime$h0123456789abcdef"),
        "spoofed non-core is_ascii::runtime MUST fail closed:\n{js_spoof}"
    );

    // Execute in Node across empty, ASCII, long ASCII (>=16B Buffer.byteLength path), Latin-1
    // `\u{80}`, BMP `\u{20AC}`, surrogate pair `😀`, and lone surrogate `\u{D800}`.
    let script = format!(
        "{RUNTIME}\n\
         {js_host_std}\n\
         {js_host_rt}\n\
         {js_bytes_rt}\n\
         {js_slice_fat}\n\
         const cases = [\n\
           ['empty', '', true],\n\
           ['ascii_short', 'hello\\x00\\x7f', true],\n\
           ['ascii_long', 'a'.repeat(64), true],\n\
           ['latin1_80', '\\x80', false],\n\
           ['latin1_long', 'a'.repeat(40) + '\\x80', false],\n\
           ['bmp_euro', 'price: €10', false],\n\
           ['bmp_long', 'a'.repeat(40) + '€', false],\n\
           ['surrogate_emoji', 'hi 😀!', false],\n\
           ['surrogate_long', 'a'.repeat(40) + '😀', false],\n\
         ];\n\
         for (const [label, s, expected] of cases) {{\n\
           if (str_ascii_host(s) !== expected) throw new Error('host_std ' + label);\n\
           if (str_ascii_rt_host(s) !== expected) throw new Error('host_rt ' + label);\n\
           const bs = __rt.bstr_in(s);\n\
           if (str_ascii_rt_bytes(bs) !== expected) throw new Error('bytes_rt ' + label);\n\
           const u8 = new TextEncoder().encode(s);\n\
           if (slice_ascii_rt_fat({{ $b: u8, $o: 0, $l: u8.length }}) !== expected) throw new Error('slice_fat ' + label);\n\
         }}\n\
         // Lone surrogate code unit must also return false in HostUtf16\n\
         if (str_ascii_host('\\uD800') !== false) throw new Error('lone surrogate');\n\
         if (str_ascii_host('a'.repeat(32) + '\\uD800') !== false) throw new Error('long lone surrogate');\n\
         console.log('ok');\n"
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node execution");
    assert!(
        out.status.success(),
        "node failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Node verification of HostUtf16 StrByteAt, BstrFindChar/RfindChar, and trim{,_start,_end}_matches across BMP, astral surrogate pairs, and predicate call order"
)]
fn wave7a_host_utf16_str_byte_at_find_char_and_trim_matches_execute_in_node() {
    use mires_object::jir::semantic::BinaryOp;
    use mires_object::jir::types::{IntWidth, SigAbi, SigDescriptor};

    let mut interns = Interns::new();
    let bool_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let char_ty = TypeId(4);
    let str_ty = TypeId(5);
    let ref_str_ty = TypeId(6);
    let fndef_ty = TypeId(7);
    let clos_ty = TypeId(8);
    let ref_mut_clos_ty = TypeId(9);

    interns.types.insert(mk_desc(1, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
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

    let fndef_def = DefinitionId {
        crate_id: 2,
        local_hash: 701,
    };
    let clos_def = DefinitionId {
        crate_id: 2,
        local_hash: 702,
    };
    let pred_sig = interns.intern_sig(SigDescriptor {
        inputs: vec![char_ty],
        output: bool_ty,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    interns.types.insert(mk_desc(
        7,
        TypeKind::FnDef {
            def: fndef_def,
            sig: pred_sig,
            instance: None,
        },
        0,
        false,
    ));
    interns.types.insert(mk_desc(
        8,
        TypeKind::Closure {
            def: clos_def,
            upvars: Vec::new(),
            fn_pointer_shim: None,
        },
        0,
        false,
    ));
    interns.types.insert(mk_desc(
        9,
        TypeKind::Reference {
            pointee: clos_ty,
            mutable: true,
        },
        4,
        false,
    ));

    let s_ascii_lit = interns.intern_str("\\/_+.#\"@[({&");
    let s_byte_at = interns.intern_str("core$str$bstr_byte_at");
    let s_str_len = interns.intern_str("core$str$len");
    let s_find_char = interns.intern_str("core$str$bstr_find_char");
    let s_rfind_char = interns.intern_str("core$str$bstr_rfind_char");
    let s_trim_both = interns.intern_str("core$str$impl_0_trim_matches$h0123456789abcdef");
    let s_trim_start = interns.intern_str("core$str$impl_0_trim_start_matches$h0123456789abcdef");
    let s_trim_end = interns.intern_str("core$str$impl_0_trim_end_matches$h0123456789abcdef");

    let item_trim_core = mk_item(801);
    let item_trim_spoof = mk_item(802);

    let mut items = host::ItemIndex::new();
    items.insert(
        item_trim_core,
        mk_entry("core$str$impl_0_trim_matches$h0123456789abcdef", 2, true),
    );
    items.insert(
        item_trim_spoof,
        mk_entry("core$str$impl_0_trim_matches$h0123456789abcdef", 2, false),
    );
    items.insert(
        ItemId {
            definition: fndef_def,
            instantiation: fndef_ty.0,
        },
        host::ItemEntry {
            name: "pred_fn".to_owned(),
            params: Some(1),
            result: Some(bool_ty),
            arguments: vec![char_ty],
            caller_location: false,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: None,
        },
    );
    items.insert(
        ItemId {
            definition: clos_def,
            instantiation: clos_ty.0,
        },
        host::ItemEntry {
            name: "pred_clos".to_owned(),
            params: Some(2),
            result: Some(bool_ty),
            arguments: vec![ref_mut_clos_ty, char_ty],
            caller_location: false,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: true,
            standard: None,
        },
    );

    let lower_host = |name: &str, func: &Func| -> String {
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), None);
        let js_name = JsName::new(name.to_owned());
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let vtables = unsize::VtableIndex::new();
        let plans = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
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
            str_repr: crate::lower::StrWireRepr::HostUtf16,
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
    };

    let vd = |ty| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };

    // 1. StrByteAt: FirstByte (idx 0), LastByte (len - 1), ConstAscii, and fail-closed dynamic idx.
    let f_first_byte = Func {
        item: mk_item(1),
        sig: Signature {
            arguments: vec![ref_str_ty],
            result: u8_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vd(ref_str_ty), vd(u32_ty), vd(u8_ty)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                mk_op(
                    Some(ValueId(1)),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                ),
                mk_op(
                    Some(ValueId(2)),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(901),
                            link_name: s_byte_at,
                        },
                        args: vec![ValueId(0), ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };

    let f_last_byte = Func {
        item: mk_item(2),
        sig: Signature {
            arguments: vec![ref_str_ty],
            result: u8_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vd(ref_str_ty),
            vd(u32_ty),
            vd(u32_ty),
            vd(u32_ty),
            vd(u8_ty),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                mk_op(
                    Some(ValueId(1)),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(902),
                            link_name: s_str_len,
                        },
                        args: vec![ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::StrLen),
                    },
                ),
                mk_op(
                    Some(ValueId(2)),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                ),
                mk_op(
                    Some(ValueId(3)),
                    OpKind::Binary {
                        op: BinaryOp::Sub,
                        l: ValueId(1),
                        r: ValueId(2),
                        ty: u32_ty,
                    },
                ),
                mk_op(
                    Some(ValueId(4)),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(903),
                            link_name: s_byte_at,
                        },
                        args: vec![ValueId(0), ValueId(3)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(4))),
        }]),
    };

    let f_const_ascii_byte = Func {
        item: mk_item(3),
        sig: Signature {
            arguments: vec![u32_ty],
            result: u8_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vd(u32_ty), vd(ref_str_ty), vd(u8_ty)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                mk_op(Some(ValueId(1)), OpKind::Const(ConstTree::Str(s_ascii_lit))),
                mk_op(
                    Some(ValueId(2)),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(904),
                            link_name: s_byte_at,
                        },
                        args: vec![ValueId(1), ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };

    let f_dyn_byte_fail = Func {
        item: mk_item(4),
        sig: Signature {
            arguments: vec![ref_str_ty, u32_ty],
            result: u8_ty,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vd(ref_str_ty), vd(u32_ty), vd(u8_ty)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![mk_op(
                Some(ValueId(2)),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(905),
                        link_name: s_byte_at,
                    },
                    args: vec![ValueId(0), ValueId(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
                },
            )],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };

    // 2. BstrFindChar / BstrRfindChar: ConstAsciiHaystack, FullRangeExistsOnly, fail-closed offset.
    let f_find_const_ascii = Func {
        item: mk_item(5),
        sig: Signature {
            arguments: vec![char_ty],
            result: u32_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vd(char_ty),
            vd(ref_str_ty),
            vd(u32_ty),
            vd(u32_ty),
            vd(u32_ty),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                mk_op(Some(ValueId(1)), OpKind::Const(ConstTree::Str(s_ascii_lit))),
                mk_op(
                    Some(ValueId(2)),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                ),
                mk_op(
                    Some(ValueId(3)),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 12,
                        width: IntWidth::W32,
                    }),
                ),
                mk_op(
                    Some(ValueId(4)),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(906),
                            link_name: s_find_char,
                        },
                        args: vec![ValueId(1), ValueId(2), ValueId(3), ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::BstrFindChar),
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(4))),
        }]),
    };

    let f_rfind_exists = Func {
        item: mk_item(6),
        sig: Signature {
            arguments: vec![ref_str_ty, char_ty],
            result: bool_ty,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vd(ref_str_ty),
            vd(char_ty),
            vd(u32_ty),
            vd(u32_ty),
            vd(u32_ty),
            vd(u32_ty),
            vd(bool_ty),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                mk_op(
                    Some(ValueId(2)),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                ),
                mk_op(
                    Some(ValueId(3)),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(907),
                            link_name: s_str_len,
                        },
                        args: vec![ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::StrLen),
                    },
                ),
                mk_op(
                    Some(ValueId(4)),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(908),
                            link_name: s_rfind_char,
                        },
                        args: vec![ValueId(0), ValueId(2), ValueId(3), ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::BstrRfindChar),
                    },
                ),
                mk_op(
                    Some(ValueId(5)),
                    OpKind::Const(ConstTree::Scalar {
                        bits: u128::from(u32::MAX),
                        width: IntWidth::W32,
                    }),
                ),
                mk_op(
                    Some(ValueId(6)),
                    OpKind::Binary {
                        op: BinaryOp::Ne,
                        l: ValueId(4),
                        r: ValueId(5),
                        ty: u32_ty,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(6))),
        }]),
    };

    let f_find_offset_fail = Func {
        item: mk_item(7),
        sig: Signature {
            arguments: vec![ref_str_ty, char_ty],
            result: u32_ty,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vd(ref_str_ty),
            vd(char_ty),
            vd(u32_ty),
            vd(u32_ty),
            vd(u32_ty),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                mk_op(
                    Some(ValueId(2)),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                ),
                mk_op(
                    Some(ValueId(3)),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(909),
                            link_name: s_str_len,
                        },
                        args: vec![ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::StrLen),
                    },
                ),
                mk_op(
                    Some(ValueId(4)),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(910),
                            link_name: s_find_char,
                        },
                        args: vec![ValueId(0), ValueId(2), ValueId(3), ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::BstrFindChar),
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(4))),
        }]),
    };

    // 3. trim_matches / trim_start_matches / trim_end_matches (const BMP, const astral, runtime char, FnDef, ZST Closure, spoof).
    let mk_const_char_trim = |id: u64, sym: mires_object::jir::interns::StrId, ch: char| Func {
        item: mk_item(id),
        sig: Signature {
            arguments: vec![ref_str_ty],
            result: ref_str_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vd(ref_str_ty), vd(char_ty), vd(ref_str_ty)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                mk_op(
                    Some(ValueId(1)),
                    OpKind::Const(ConstTree::Scalar {
                        bits: u128::from(ch as u32),
                        width: IntWidth::W32,
                    }),
                ),
                mk_op(
                    Some(ValueId(2)),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item_trim_core,
                            link_name: sym,
                        },
                        args: vec![ValueId(0), ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };

    let mk_param_trim =
        |id: u64, callee_item: ItemId, sym: mires_object::jir::interns::StrId, pred_ty: TypeId| {
            Func {
                item: mk_item(id),
                sig: Signature {
                    arguments: vec![ref_str_ty, pred_ty],
                    result: ref_str_ty,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
                cells: IndexVec::new(),
                values: IndexVec::from(vec![vd(ref_str_ty), vd(pred_ty), vd(ref_str_ty)]),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![ValueId(0), ValueId(1)],
                    plain_ops: vec![mk_op(
                        Some(ValueId(2)),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: callee_item,
                                link_name: sym,
                            },
                            args: vec![ValueId(0), ValueId(1)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    )],
                    term: RTerm::Return(Some(ValueId(2))),
                }]),
            }
        };

    let js_first = lower_host("first_byte", &f_first_byte);
    let js_last = lower_host("last_byte", &f_last_byte);
    let js_const_b = lower_host("const_ascii_byte", &f_const_ascii_byte);
    let js_dyn_fail = lower_host("dyn_byte_fail", &f_dyn_byte_fail);
    let js_find_const = lower_host("find_const_ascii", &f_find_const_ascii);
    let js_rfind_ex = lower_host("rfind_exists", &f_rfind_exists);
    let js_find_off_fail = lower_host("find_off_fail", &f_find_offset_fail);

    let js_trim_bmp = lower_host("trim_bmp", &mk_const_char_trim(10, s_trim_both, '€'));
    let js_trim_astral = lower_host("trim_astral", &mk_const_char_trim(11, s_trim_both, '🎉'));
    let js_trim_start_astral = lower_host(
        "trim_start_astral",
        &mk_const_char_trim(12, s_trim_start, '🎉'),
    );
    let js_trim_end_astral =
        lower_host("trim_end_astral", &mk_const_char_trim(13, s_trim_end, '🎉'));
    let js_trim_dyn_char = lower_host(
        "trim_dyn_char",
        &mk_param_trim(14, item_trim_core, s_trim_both, char_ty),
    );
    let js_trim_fndef = lower_host(
        "trim_fndef",
        &mk_param_trim(15, item_trim_core, s_trim_both, fndef_ty),
    );
    let js_trim_clos = lower_host(
        "trim_clos",
        &mk_param_trim(16, item_trim_core, s_trim_both, clos_ty),
    );
    let js_trim_start_clos = lower_host(
        "trim_start_clos",
        &mk_param_trim(17, item_trim_core, s_trim_start, clos_ty),
    );
    let js_trim_end_clos = lower_host(
        "trim_end_clos",
        &mk_param_trim(18, item_trim_core, s_trim_end, clos_ty),
    );
    let js_trim_spoof = lower_host(
        "trim_spoof",
        &mk_param_trim(19, item_trim_spoof, s_trim_both, char_ty),
    );

    // Structural assertions: direct lowering on positive cases, fail-closed on negatives.
    assert!(
        !js_first.contains("bstr_byte_at") && js_first.contains("charCodeAt(0)"),
        "HostUtf16 FirstByte must lower inline via charCodeAt(0):\n{js_first}"
    );
    assert!(
        !js_last.contains("bstr_byte_at") && !js_last.contains("utf8_byte_len"),
        "HostUtf16 LastByte must lower inline via O(1) UTF-16 trailing unit:\n{js_last}"
    );
    assert!(
        !js_const_b.contains("bstr_byte_at") && js_const_b.contains("charCodeAt("),
        "HostUtf16 ConstAscii StrByteAt must lower via charCodeAt:\n{js_const_b}"
    );
    assert!(
        js_dyn_fail.contains("core$str$bstr_byte_at"),
        "HostUtf16 arbitrary-index StrByteAt MUST fail closed:\n{js_dyn_fail}"
    );
    assert!(
        !js_find_const.contains("bstr_find_char") && js_find_const.contains("indexOf("),
        "HostUtf16 ConstAsciiHaystack BstrFindChar must lower via indexOf:\n{js_find_const}"
    );
    assert!(
        !js_rfind_ex.contains("bstr_rfind_char")
            && !js_rfind_ex.contains("utf8_byte_len")
            && (js_rfind_ex.contains("indexOf(") || js_rfind_ex.contains("includes(")),
        "HostUtf16 FullRangeExistsOnly BstrRfindChar must lower via indexOf/includes without utf8_byte_len:\n{js_rfind_ex}"
    );
    assert!(
        js_find_off_fail.contains("core$str$bstr_find_char"),
        "HostUtf16 offset-exposing BstrFindChar MUST fail closed:\n{js_find_off_fail}"
    );
    assert!(
        !js_trim_bmp.contains("trim_matches")
            && !js_trim_astral.contains("trim_matches")
            && !js_trim_fndef.contains("trim_matches")
            && !js_trim_clos.contains("trim_matches"),
        "HostUtf16 authenticated trim_matches must lower directly without calling Bytes fallback"
    );
    assert!(
        js_trim_spoof.contains("core$str$impl_0_trim_matches$h0123456789abcdef"),
        "non-core spoofed trim_matches MUST fail closed:\n{js_trim_spoof}"
    );

    // Behavioral Node execution matching exact Rust UTF-8 semantics across BMP + astral scalars.
    let script = format!(
        "{js_first}\n{js_last}\n{js_const_b}\n{js_find_const}\n{js_rfind_ex}\n\
         {js_trim_bmp}\n{js_trim_astral}\n{js_trim_start_astral}\n{js_trim_end_astral}\n\
         {js_trim_dyn_char}\n{js_trim_fndef}\n{js_trim_clos}\n{js_trim_start_clos}\n{js_trim_end_clos}\n\
         const te = new TextEncoder();\n\
         // 1. StrByteAt FirstByte / LastByte across 1B, 2B, 3B, and 4B astral boundaries\n\
         const byteCases = ['A', 'hello', '\\x7f', '\\u0080', 'é', '\\u07ff', '\\u0800', '€', '\\u3000', '\\uffff', '\\u{{10000}}', '🎉', '\\u{{10ffff}}', '🎉aé', 'é🎉'];\n\
         for (const s of byteCases) {{\n\
           const u8 = te.encode(s);\n\
           if (first_byte(s) !== u8[0]) throw new Error('first_byte mismatch for ' + s + ': got ' + first_byte(s) + ' want ' + u8[0]);\n\
           if (last_byte(s) !== u8[u8.length - 1]) throw new Error('last_byte mismatch for ' + s + ': got ' + last_byte(s) + ' want ' + u8[u8.length - 1]);\n\
         }}\n\
         if (const_ascii_byte(0) !== 92 || const_ascii_byte(11) !== 38) throw new Error('const_ascii_byte');\n\
         // 2. BstrFindChar ConstAsciiHaystack + FullRangeExistsOnly\n\
         if (find_const_ascii(47) !== 1) throw new Error('find slash');\n\
         if (find_const_ascii(38) !== 11) throw new Error('find amp');\n\
         if (find_const_ascii(0x20ac) !== 4294967295) throw new Error('find non-ascii in ascii');\n\
         if (find_const_ascii(0x1f389) !== 4294967295) throw new Error('find emoji in ascii');\n\
         if (!rfind_exists('a🎉b€c', 0x1f389) || !rfind_exists('a🎉b€c', 0x20ac) || !rfind_exists('a🎉b€c', 99)) throw new Error('rfind hit');\n\
         if (rfind_exists('a🎉b€c', 0x1f600) || rfind_exists('', 97)) throw new Error('rfind miss');\n\
         // 3. trim_matches / trim_start_matches / trim_end_matches const BMP / astral / runtime char\n\
         if (trim_bmp('€€hi€') !== 'hi' || trim_bmp('€€') !== '' || trim_bmp('') !== '') throw new Error('trim_bmp');\n\
         if (trim_astral('🎉🎉a🎉b🎉') !== 'a🎉b' || trim_astral('🎉🎉') !== '' || trim_astral('a') !== 'a') throw new Error('trim_astral');\n\
         if (trim_start_astral('🎉🎉a🎉') !== 'a🎉' || trim_end_astral('🎉a🎉🎉') !== '🎉a') throw new Error('trim_start_end_astral');\n\
         if (trim_dyn_char('🎉🎉x🎉', 0x1f389) !== 'x' || trim_dyn_char('  x  ', 32) !== 'x') throw new Error('trim_dyn_char');\n\
         // 4. Predicate evaluation order & exact call count (first rejected char NEVER called twice!)\n\
         let log = [];\n\
         function pred_fn(cp) {{ log.push(cp); return cp === 0x1f389 || cp === 32; }}\n\
         function pred_clos(env, cp) {{ if (env !== void 0) throw new Error('bad env'); log.push(cp); return cp === 0x1f389 || cp === 32; }}\n\
         if (trim_fndef('🎉 a 🎉', void 0) !== 'a') throw new Error('trim_fndef basic');\n\
         // Exact Rust CharPredicateSearcher call order: front matches 🎉, ' ', rejects 'a'; back matches 🎉, ' ', stops at bound!\n\
         const want1 = [0x1f389, 32, 97, 0x1f389, 32];\n\
         if (JSON.stringify(log) !== JSON.stringify(want1)) throw new Error('fndef order: ' + JSON.stringify(log));\n\
         // Single non-matching astral char: predicate called ONCE (not twice!)\n\
         log = [];\n\
         if (trim_clos('😀', void 0) !== '😀') throw new Error('trim_clos single astral');\n\
         if (JSON.stringify(log) !== JSON.stringify([0x1f600])) throw new Error('single astral called twice: ' + JSON.stringify(log));\n\
         // All-matching string: backward scan skipped!\n\
         log = [];\n\
         if (trim_clos('🎉 ', void 0) !== '') throw new Error('trim_clos all match');\n\
         if (JSON.stringify(log) !== JSON.stringify([0x1f389, 32])) throw new Error('all match order: ' + JSON.stringify(log));\n\
         // Empty string: zero predicate calls!\n\
         log = [];\n\
         if (trim_clos('', void 0) !== '') throw new Error('trim_clos empty');\n\
         if (log.length !== 0) throw new Error('empty called pred');\n\
         // Start & end with ZST closure over astral pairs\n\
         if (trim_start_clos('🎉 😀🎉', void 0) !== '😀🎉') throw new Error('trim_start_clos');\n\
         if (trim_end_clos('🎉😀 🎉', void 0) !== '🎉😀') throw new Error('trim_end_clos');\n\
         console.log('OK');\n"
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node execution");
    assert!(
        out.status.success(),
        "node failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Node-executed BMP + astral UTF-16 parity tests for Wave 7B InternalUtf8Search and diverging formatted panic_fmt"
)]
fn wave7b_host_utf16_internal_utf8_search_and_div_panic_fmt_execute_in_node() {
    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, SwitchCase};
    use mires_object::jir::origin::SourceFact;
    use mires_object::jir::semantic::{DirectItemRef, UnaryOp};
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
        NominalAbi, PinnedBoundary, PointerForm, SigAbi, SigDescriptor, StructMeta, TypeDescriptor,
    };
    use std::num::NonZeroU64;

    let mut interns = Interns::new();
    let sized = |s: u64, a: u64| LayoutFacts::sized(s, NonZeroU64::new(a).unwrap());
    let def = |h: u64| DefinitionId {
        crate_id: 2,
        local_hash: h,
    };

    let t_unit = TypeId(1);
    let t_bool = TypeId(2);
    let t_u8 = TypeId(3);
    let t_u32 = TypeId(4);
    let t_char = TypeId(5);
    let t_never = TypeId(6);
    let t_str = TypeId(7);
    let t_ref_str = TypeId(8);
    let t_const_str = TypeId(9);
    let t_ref_ref_str = TypeId(10);
    let t_const_ref_str = TypeId(11);
    let t_const_unit = TypeId(12);
    let t_slice_u8 = TypeId(13);
    let t_ref_slice_u8 = TypeId(14);
    let t_const_slice_u8 = TypeId(15);
    let t_const_u8 = TypeId(16);
    let t_arr_u8_4 = TypeId(17);
    let t_ref_arr_u8_4 = TypeId(18);
    let t_fndef_disp_core = TypeId(19);
    let t_fnptr_disp = TypeId(20);
    let t_fnptr_erased = TypeId(21);
    let t_arg_type = TypeId(22);
    let t_argument = TypeId(23);
    let t_arr_arg_1 = TypeId(24);
    let t_ref_arr_arg_1 = TypeId(25);
    let t_arr_arg_2 = TypeId(26);
    let t_ref_arr_arg_2 = TypeId(27);
    let t_const_argument = TypeId(28);
    let t_arguments = TypeId(29);
    let t_location = TypeId(30);

    let s_f0 = interns.intern_str("0");
    let s_f1 = interns.intern_str("1");
    let s_loc = interns.intern_str("Location");
    let s_file_k = interns.intern_str("file");
    let s_line_k = interns.intern_str("line");
    let s_col_k = interns.intern_str("col");
    let s_arg_type = interns.intern_str("ArgumentType");
    let s_argument = interns.intern_str("Argument");
    let s_arguments = interns.intern_str("Arguments");
    let s_find_char = interns.intern_str("core$str$bstr_find_char");
    let s_rfind_char = interns.intern_str("core$str$bstr_rfind_char");
    let s_panic_fmt = interns.intern_str("core$panicking$panic_fmt$h0123456789abcdef");
    let s_disp_core = interns.intern_str("core$fmt$impl_82_fmt$had4f12404cb275a9");
    let s_file_ascii = interns.intern_str("src/test.rs");
    let fact_ascii = interns.intern_source_fact(SourceFact {
        file: s_file_ascii,
        line: 42,
        col: 9,
    });

    let core_panic_id = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 920,
        },
        instantiation: 0,
    };
    let spoof_panic_id = ItemId {
        definition: DefinitionId {
            crate_id: 9,
            local_hash: 920,
        },
        instantiation: 0,
    };
    let core_disp_id = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 921,
        },
        instantiation: 0,
    };

    interns.types.insert(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(t_unit),
    });
    interns.types.insert(TypeDescriptor {
        id: t_bool,
        name: None,
        kind: TypeKind::Bool,
        layout: sized(1, 1),
        js: JsFacts::plain(t_bool),
    });
    interns.types.insert(TypeDescriptor {
        id: t_u8,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: sized(1, 1),
        js: JsFacts {
            byte_element: true,
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W8,
            }),
            ..JsFacts::plain(t_u8)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: sized(4, 4),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(t_u32)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_char,
        name: None,
        kind: TypeKind::Char,
        layout: sized(4, 4),
        js: JsFacts::plain(t_char),
    });
    interns.types.insert(TypeDescriptor {
        id: t_never,
        name: None,
        kind: TypeKind::Never,
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(t_never),
    });
    interns.types.insert(TypeDescriptor {
        id: t_str,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
        js: JsFacts::plain(t_str),
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_str,
        name: None,
        kind: TypeKind::Reference {
            mutable: false,
            pointee: t_str,
        },
        layout: sized(8, 4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Str),
            ..JsFacts::plain(t_ref_str)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_const_str,
        name: None,
        kind: TypeKind::RawPointer {
            mutable: false,
            pointee: t_str,
        },
        layout: sized(8, 4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Str),
            ..JsFacts::plain(t_const_str)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_ref_str,
        name: None,
        kind: TypeKind::Reference {
            mutable: false,
            pointee: t_ref_str,
        },
        layout: sized(4, 4),
        js: JsFacts::plain(t_ref_ref_str),
    });
    interns.types.insert(TypeDescriptor {
        id: t_const_ref_str,
        name: None,
        kind: TypeKind::RawPointer {
            mutable: false,
            pointee: t_ref_str,
        },
        layout: sized(4, 4),
        js: JsFacts::plain(t_const_ref_str),
    });
    interns.types.insert(TypeDescriptor {
        id: t_const_unit,
        name: None,
        kind: TypeKind::RawPointer {
            mutable: false,
            pointee: t_unit,
        },
        layout: sized(4, 4),
        js: JsFacts::plain(t_const_unit),
    });
    interns.types.insert(TypeDescriptor {
        id: t_slice_u8,
        name: None,
        kind: TypeKind::Slice(t_u8),
        layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
        js: JsFacts::plain(t_slice_u8),
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_slice_u8,
        name: None,
        kind: TypeKind::Reference {
            mutable: false,
            pointee: t_slice_u8,
        },
        layout: sized(8, 4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::FatSlice),
            ..JsFacts::plain(t_ref_slice_u8)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_const_slice_u8,
        name: None,
        kind: TypeKind::RawPointer {
            mutable: false,
            pointee: t_slice_u8,
        },
        layout: sized(8, 4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::FatSlice),
            ..JsFacts::plain(t_const_slice_u8)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_const_u8,
        name: None,
        kind: TypeKind::RawPointer {
            mutable: false,
            pointee: t_u8,
        },
        layout: sized(4, 4),
        js: JsFacts::plain(t_const_u8),
    });
    interns.types.insert(TypeDescriptor {
        id: t_arr_u8_4,
        name: None,
        kind: TypeKind::Array {
            element: t_u8,
            length: 4,
        },
        layout: sized(4, 1),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t_arr_u8_4)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_arr_u8_4,
        name: None,
        kind: TypeKind::Reference {
            mutable: false,
            pointee: t_arr_u8_4,
        },
        layout: sized(4, 4),
        js: JsFacts::plain(t_ref_arr_u8_4),
    });
    let sig_disp = interns.intern_sig(SigDescriptor {
        inputs: vec![t_ref_ref_str],
        output: t_bool,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    let sig_erased = interns.intern_sig(SigDescriptor {
        inputs: vec![t_const_unit],
        output: t_bool,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    interns.types.insert(TypeDescriptor {
        id: t_fndef_disp_core,
        name: None,
        kind: TypeKind::FnDef {
            def: core_disp_id.definition,
            sig: sig_disp,
            instance: Some(DirectItemRef {
                item: core_disp_id,
                link_name: s_disp_core,
            }),
        },
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(t_fndef_disp_core),
    });
    interns.types.insert(TypeDescriptor {
        id: t_fnptr_disp,
        name: None,
        kind: TypeKind::FnPtr { sig: sig_disp },
        layout: sized(4, 4),
        js: JsFacts::plain(t_fnptr_disp),
    });
    interns.types.insert(TypeDescriptor {
        id: t_fnptr_erased,
        name: None,
        kind: TypeKind::FnPtr { sig: sig_erased },
        layout: sized(4, 4),
        js: JsFacts::plain(t_fnptr_erased),
    });
    interns.types.insert(TypeDescriptor {
        id: t_arg_type,
        name: Some(s_arg_type),
        kind: TypeKind::Adt {
            def: def(10),
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_arg_type,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_const_unit,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_f1),
                        ty: t_fnptr_erased,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: sized(8, 4),
        js: JsFacts::plain(t_arg_type),
    });
    interns.types.insert(TypeDescriptor {
        id: t_argument,
        name: Some(s_argument),
        kind: TypeKind::Adt {
            def: def(11),
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_argument,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: t_arg_type,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: sized(8, 4),
        js: JsFacts::plain(t_argument),
    });
    interns.types.insert(TypeDescriptor {
        id: t_arr_arg_1,
        name: None,
        kind: TypeKind::Array {
            element: t_argument,
            length: 1,
        },
        layout: sized(8, 4),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t_arr_arg_1)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_arr_arg_1,
        name: None,
        kind: TypeKind::Reference {
            mutable: false,
            pointee: t_arr_arg_1,
        },
        layout: sized(4, 4),
        js: JsFacts::plain(t_ref_arr_arg_1),
    });
    interns.types.insert(TypeDescriptor {
        id: t_arr_arg_2,
        name: None,
        kind: TypeKind::Array {
            element: t_argument,
            length: 2,
        },
        layout: sized(16, 4),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t_arr_arg_2)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_arr_arg_2,
        name: None,
        kind: TypeKind::Reference {
            mutable: false,
            pointee: t_arr_arg_2,
        },
        layout: sized(4, 4),
        js: JsFacts::plain(t_ref_arr_arg_2),
    });
    interns.types.insert(TypeDescriptor {
        id: t_const_argument,
        name: None,
        kind: TypeKind::RawPointer {
            mutable: false,
            pointee: t_argument,
        },
        layout: sized(4, 4),
        js: JsFacts::plain(t_const_argument),
    });
    interns.types.insert(TypeDescriptor {
        id: t_arguments,
        name: Some(s_arguments),
        kind: TypeKind::Adt {
            def: def(12),
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_arguments,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_const_u8,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_f1),
                        ty: t_const_argument,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: sized(8, 4),
        js: JsFacts::plain(t_arguments),
    });
    interns.types.insert(TypeDescriptor {
        id: t_location,
        name: Some(s_loc),
        kind: TypeKind::Adt {
            def: def(13),
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_loc,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_file_k),
                        ty: t_ref_str,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_line_k),
                        ty: t_u32,
                        offset: 8,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_col_k),
                        ty: t_u32,
                        offset: 12,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: sized(16, 4),
        js: JsFacts::plain(t_location),
    });

    let mut items = host::ItemIndex::new();
    items.insert(
        core_panic_id,
        host::ItemEntry {
            name: "core$panicking$panic_fmt$h0123456789abcdef".to_owned(),
            params: Some(2),
            arguments: vec![t_arguments],
            result: Some(t_never),
            caller_location: true,
            caller_location_def: None,
            is_core: true,
            is_zst_closure_receiver: false,
            standard: None,
        },
    );
    items.insert(
        spoof_panic_id,
        host::ItemEntry {
            name: "core$panicking$panic_fmt$h0123456789abcdef".to_owned(),
            params: Some(2),
            arguments: vec![t_arguments],
            result: Some(t_never),
            caller_location: true,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: None,
        },
    );
    items.insert(
        core_disp_id,
        host::ItemEntry {
            name: "core$fmt$impl_82_fmt$had4f12404cb275a9".to_owned(),
            params: Some(1),
            arguments: vec![t_ref_ref_str],
            result: Some(t_bool),
            caller_location: false,
            caller_location_def: None,
            is_core: true,
            is_zst_closure_receiver: false,
            standard: None,
        },
    );

    let mut hoisted: std::collections::BTreeMap<JsName, jsast::Expr> =
        std::collections::BTreeMap::new();
    let mut lower_with_repr =
        |fn_name: &str, f: &Func, repr: crate::lower::StrWireRepr| -> String {
            let body = Body::Function(FnBody {
                item: f.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: f.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(fn_name), None);
            let js_name = JsName::new(fn_name.to_owned());
            let opts = Opts::default()
                .with_optimizer(OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed));
            let vtables = unsize::VtableIndex::new();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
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
                str_repr: repr,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = f
                .clone()
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid test func");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower");
            hoisted.extend(lowered.hoisted_consts);
            jsast::stmt_to_string(&lowered.decl)
        };

    // Part A: InternalUtf8Search (`BstrFindChar` / `BstrRfindChar`) feeding a pure `&str` prefix
    // sub-slice (`*const str -> *const u8 -> Offset -> SliceView -> *const str -> &str`).
    let mk_internal_split = |id: u64, std_op: StandardOperation, const_ch: Option<char>| -> Func {
        let mut args_sig = vec![t_ref_str];
        if const_ch.is_none() {
            args_sig.push(t_char);
        }
        let mut b = FuncBuilder::new(
            mk_item(id),
            Signature {
                arguments: args_sig.clone(),
                result: t_ref_str,
                abi: AbiSignature {
                    parameters: args_sig.len() as u16,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let s = b.param(t_ref_str, OriginId(0));
        let needle = match const_ch {
            Some(ch) => b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(ch as u32),
                    width: IntWidth::W32,
                }),
                t_char,
                OriginId(0),
            ),
            None => b.param(t_char, OriginId(0)),
        };
        let bb_hit = b.block();
        let bb_miss = b.block();
        let as_bytes = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: s,
                from: t_ref_str,
                to: t_ref_slice_u8,
            },
            t_ref_slice_u8,
            OriginId(0),
        );
        let end = b.op(
            e,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: as_bytes,
                ty: t_ref_slice_u8,
            },
            t_u32,
            OriginId(0),
        );
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        let link = if std_op == StandardOperation::BstrFindChar {
            s_find_char
        } else {
            s_rfind_char
        };
        let found = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(800 + id),
                    link_name: link,
                },
                args: vec![s, zero, end, needle],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(std_op),
            },
            t_u32,
            OriginId(0),
        );
        b.terminate(
            e,
            RTerm::Switch {
                scrut: found,
                scrut_ty: t_u32,
                cases: vec![SwitchCase::bare(u128::from(u32::MAX), bb_miss)],
                default: BlockTarget::bare(bb_hit),
            },
        );
        let raw_s = b.op(
            bb_hit,
            OpKind::RawView {
                root: Root::Value(s),
                path: vec![Proj::Deref],
                mutable: false,
            },
            t_const_str,
            OriginId(0),
        );
        let raw_u8 = b.op(
            bb_hit,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_s,
                from: t_const_str,
                to: t_const_u8,
            },
            t_const_u8,
            OriginId(0),
        );
        let sv = b.op(
            bb_hit,
            OpKind::SliceView {
                ptr: raw_u8,
                len: found,
            },
            t_const_slice_u8,
            OriginId(0),
        );
        let back_str = b.op(
            bb_hit,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: sv,
                from: t_const_slice_u8,
                to: t_const_str,
            },
            t_const_str,
            OriginId(0),
        );
        let res_str = b.op(
            bb_hit,
            OpKind::BorrowView {
                root: Root::Value(back_str),
                path: vec![Proj::Deref],
                mutable: false,
            },
            t_ref_str,
            OriginId(0),
        );
        b.terminate(bb_hit, RTerm::Return(Some(res_str)));
        b.terminate(bb_miss, RTerm::Return(Some(s)));
        b.finish()
    };

    let js_split_ascii = lower_with_repr(
        "split_ascii",
        &mk_internal_split(1, StandardOperation::BstrFindChar, Some(' ')),
        crate::lower::StrWireRepr::HostUtf16,
    );
    let js_split_bmp = lower_with_repr(
        "split_bmp",
        &mk_internal_split(2, StandardOperation::BstrFindChar, Some('é')),
        crate::lower::StrWireRepr::HostUtf16,
    );
    let js_split_astral = lower_with_repr(
        "split_astral",
        &mk_internal_split(3, StandardOperation::BstrFindChar, Some('😀')),
        crate::lower::StrWireRepr::HostUtf16,
    );
    let js_rsplit_dyn = lower_with_repr(
        "rsplit_dyn",
        &mk_internal_split(4, StandardOperation::BstrRfindChar, None),
        crate::lower::StrWireRepr::HostUtf16,
    );

    assert!(
        js_split_ascii.contains("__rt.bstr_in(")
            && !js_split_ascii.contains("core$str$bstr_find_char"),
        "InternalUtf8Search const ASCII must lower via __rt.bstr_in:\n{js_split_ascii}"
    );
    assert!(
        js_split_bmp.contains("__rt.bstr_in(") && !js_split_bmp.contains("core$str$bstr_find_char"),
        "InternalUtf8Search const BMP must lower via __rt.bstr_in:\n{js_split_bmp}"
    );
    assert!(
        js_split_astral.contains("__rt.bstr_in(")
            && !js_split_astral.contains("core$str$bstr_find_char"),
        "InternalUtf8Search const astral must lower via __rt.bstr_in:\n{js_split_astral}"
    );
    assert!(
        js_rsplit_dyn.contains("__rt.bstr_in(") && js_rsplit_dyn.contains("__rt.bstr_rfind_char("),
        "InternalUtf8Search runtime char must lower via __rt.bstr_in + __rt.bstr_rfind_char:\n{js_rsplit_dyn}"
    );

    // Part B: Diverging formatted `&str` `core::panicking::panic_fmt` cell conversion.
    let mk_panic_fn = |id: u64, panic_cid: ItemId, dup_placeholder: bool| -> Func {
        let mut b = FuncBuilder::new(
            mk_item(id),
            Signature {
                arguments: vec![t_bool, t_ref_str],
                result: t_ref_str,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let cond = b.param(t_bool, OriginId(0));
        let op_str = b.param(t_ref_str, OriginId(0));
        let bb_ok = b.block();
        let bb_panic = b.block();
        b.terminate(
            e,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: t_bool,
                cases: vec![SwitchCase::bare(1, bb_ok)],
                default: BlockTarget::bare(bb_panic),
            },
        );
        b.terminate(bb_ok, RTerm::Return(Some(op_str)));
        let cell = b.cell(t_ref_str, true, OriginId(0));
        b.effect(bb_panic, OpKind::CellAlloc(cell), OriginId(0));
        b.effect(bb_panic, OpKind::CellStore { cell, v: op_str }, OriginId(0));
        let mk_arg = |b: &mut FuncBuilder| -> ValueId {
            let rc = b.op(
                bb_panic,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_ref_str,
                OriginId(0),
            );
            let rw = b.op(
                bb_panic,
                OpKind::RawView {
                    root: Root::Value(rc),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                t_const_ref_str,
                OriginId(0),
            );
            let ev = b.op(
                bb_panic,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: rw,
                    from: t_const_ref_str,
                    to: t_const_unit,
                },
                t_const_unit,
                OriginId(0),
            );
            let fd = b.op(
                bb_panic,
                OpKind::Const(ConstTree::Unit),
                t_fndef_disp_core,
                OriginId(0),
            );
            let fp = b.op(
                bb_panic,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: fd,
                    from: t_fndef_disp_core,
                    to: t_fnptr_disp,
                },
                t_fnptr_disp,
                OriginId(0),
            );
            let fpe = b.op(
                bb_panic,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: fp,
                    from: t_fnptr_disp,
                    to: t_fnptr_erased,
                },
                t_fnptr_erased,
                OriginId(0),
            );
            let at = b.op(
                bb_panic,
                OpKind::Aggregate {
                    ty: t_arg_type,
                    variant: 0,
                    active_field: None,
                    fields: vec![ev, fpe],
                },
                t_arg_type,
                OriginId(0),
            );
            b.op(
                bb_panic,
                OpKind::Aggregate {
                    ty: t_argument,
                    variant: 0,
                    active_field: None,
                    fields: vec![at],
                },
                t_argument,
                OriginId(0),
            )
        };
        let (arr_ty, ref_arr_ty, elems) = if dup_placeholder {
            let a0 = mk_arg(&mut b);
            let a1 = mk_arg(&mut b);
            (t_arr_arg_2, t_ref_arr_arg_2, vec![a0, a1])
        } else {
            let a0 = mk_arg(&mut b);
            (t_arr_arg_1, t_ref_arr_arg_1, vec![a0])
        };
        let arr_v = b.op(
            bb_panic,
            OpKind::Aggregate {
                ty: arr_ty,
                variant: 0,
                active_field: None,
                fields: elems,
            },
            arr_ty,
            OriginId(0),
        );
        let ref_arr = b.op(
            bb_panic,
            OpKind::BorrowView {
                root: Root::Value(arr_v),
                path: Vec::new(),
                mutable: false,
            },
            ref_arr_ty,
            OriginId(0),
        );
        let tmpl_c = b.op(
            bb_panic,
            OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Aggregate(vec![
                    ConstTree::Scalar {
                        bits: 65,
                        width: IntWidth::W8,
                    };
                    4
                ])))),
            t_ref_arr_u8_4,
            OriginId(0),
        );
        let tmpl_p = b.op(
            bb_panic,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: tmpl_c,
                from: t_ref_arr_u8_4,
                to: t_const_u8,
            },
            t_const_u8,
            OriginId(0),
        );
        let args_p = b.op(
            bb_panic,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: ref_arr,
                from: ref_arr_ty,
                to: t_const_argument,
            },
            t_const_argument,
            OriginId(0),
        );
        let fmt_args = b.op(
            bb_panic,
            OpKind::Aggregate {
                ty: t_arguments,
                variant: 0,
                active_field: None,
                fields: vec![tmpl_p, args_p],
            },
            t_arguments,
            OriginId(0),
        );
        b.effect(
            bb_panic,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: panic_cid,
                    link_name: s_panic_fmt,
                },
                args: vec![fmt_args],
                track_caller: CallerLocation::Site(fact_ascii),
                semantic: CallSemantic::Ordinary,
            },
            OriginId(0),
        );
        b.terminate(bb_panic, RTerm::Unreachable);
        b.finish()
    };

    let js_panic_one = lower_with_repr(
        "panic_fmt_one",
        &mk_panic_fn(10, core_panic_id, false),
        crate::lower::StrWireRepr::HostUtf16,
    );
    let js_panic_dup = lower_with_repr(
        "panic_fmt_dup",
        &mk_panic_fn(11, core_panic_id, true),
        crate::lower::StrWireRepr::HostUtf16,
    );
    let js_panic_spoof = lower_with_repr(
        "panic_fmt_spoof",
        &mk_panic_fn(12, spoof_panic_id, false),
        crate::lower::StrWireRepr::HostUtf16,
    );
    let js_panic_bytes = lower_with_repr(
        "panic_fmt_bytes",
        &mk_panic_fn(13, core_panic_id, false),
        crate::lower::StrWireRepr::Bytes,
    );

    assert_eq!(
        js_panic_one.matches("__rt.bstr_in(").count(),
        1,
        "HostUtf16 diverging panic_fmt must emit exactly one __rt.bstr_in:\n{js_panic_one}"
    );
    assert_eq!(
        js_panic_dup.matches("__rt.bstr_in(").count(),
        1,
        "HostUtf16 duplicate-placeholder diverging panic_fmt must deduplicate __rt.bstr_in to 1 call:\n{js_panic_dup}"
    );
    assert!(
        !js_panic_spoof.contains("__rt.bstr_in("),
        "spoofed non-core panic_fmt MUST fail closed without emitting __rt.bstr_in:\n{js_panic_spoof}"
    );
    assert!(
        !js_panic_bytes.contains("__rt.bstr_in("),
        "Bytes-mode panic_fmt MUST NOT emit __rt.bstr_in:\n{js_panic_bytes}"
    );

    let hoisted_js: String = hoisted
        .into_iter()
        .map(|(name, expr)| {
            format!(
                "const {} = {};",
                name.as_str(),
                jsast::expr_to_string(&expr)
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let shim = mires_runtime::runtime_shim::SHIM;
    let script = format!(
        "{shim}\n{hoisted_js}\n\
         {js_split_ascii}\n{js_split_bmp}\n{js_split_astral}\n{js_rsplit_dyn}\n\
         {js_panic_one}\n{js_panic_dup}\n\
         // Part A: UTF-16 BMP + astral parity for InternalUtf8Search + pure &str sub-slice\n\
         if (split_ascii('hello world') !== 'hello') throw new Error('split_ascii basic');\n\
         if (split_ascii('café 😀 world') !== 'café') throw new Error('split_ascii bmp+astral: ' + split_ascii('café 😀 world'));\n\
         if (split_ascii('😀€ world') !== '😀€') throw new Error('split_ascii astral+3b');\n\
         if (split_ascii('nospace😀') !== 'nospace😀') throw new Error('split_ascii miss');\n\
         if (split_bmp('🎉café€ world') !== '🎉caf') throw new Error('split_bmp astral prefix: ' + split_bmp('🎉café€ world'));\n\
         if (split_bmp('éstart') !== '') throw new Error('split_bmp at 0');\n\
         if (split_astral('café €😀tail') !== 'café €') throw new Error('split_astral bmp prefix: ' + split_astral('café €😀tail'));\n\
         if (split_astral('😀first') !== '') throw new Error('split_astral at 0');\n\
         if (rsplit_dyn('🎉café 😀 mid😀end', 0x1f600) !== '🎉café 😀 mid') throw new Error('rsplit_dyn astral: ' + rsplit_dyn('🎉café 😀 mid😀end', 0x1f600));\n\
         if (rsplit_dyn('a€b€c', 0x20ac) !== 'a€b') throw new Error('rsplit_dyn bmp');\n\
         if (rsplit_dyn('🎉café', 32) !== '🎉café') throw new Error('rsplit_dyn miss');\n\
         // Part B: Diverging formatted &str panic_fmt receives exact UTF-8 byte-string (no double encode!)\n\
         const captured = [];\n\
         function core$fmt$impl_82_fmt$had4f12404cb275a9(ptr) {{ return ptr.$b[ptr.$o]; }}\n\
         function core$panicking$panic_fmt$h0123456789abcdef(args, loc) {{\n\
           const out = [];\n\
           const arr = args[1].$b;\n\
           for (let i = 0; i < arr.length; i++) {{\n\
             const item = arr[i][0];\n\
             out.push(item[1](item[0]));\n\
           }}\n\
           captured.push({{ out, file: loc && loc.file }});\n\
           throw new Error('PANIC_CAUGHT');\n\
         }}\n\
         const te = new TextEncoder();\n\
         const toBstr = (s) => Array.from(te.encode(s), (b) => String.fromCharCode(b)).join('');\n\
         for (const s of ['add', 'café€', '🎉😀aé']) {{\n\
           if (panic_fmt_one(true, s) !== s) throw new Error('ok path mutated ' + s);\n\
           captured.length = 0;\n\
           let threw = false;\n\
           try {{ panic_fmt_one(false, s); }} catch (e) {{ if (e.message !== 'PANIC_CAUGHT') throw new Error('unexpected in panic_fmt_one: ' + e.stack + '\\nJS:\\n' + panic_fmt_one.toString()); threw = true; }}\n\
           if (!threw || captured.length !== 1 || captured[0].out[0] !== toBstr(s) || captured[0].file !== 'src/test.rs') {{\n\
             throw new Error('panic_fmt_one mismatch for ' + s + ': ' + JSON.stringify(captured));\n\
           }}\n\
           captured.length = 0;\n\
           threw = false;\n\
           try {{ panic_fmt_dup(false, s); }} catch (e) {{ if (e.message !== 'PANIC_CAUGHT') throw new Error('unexpected in panic_fmt_dup: ' + e.stack + '\\nJS:\\n' + panic_fmt_dup.toString()); threw = true; }}\n\
           if (!threw || captured.length !== 1 || captured[0].out.length !== 2 || captured[0].out[0] !== toBstr(s) || captured[0].out[1] !== toBstr(s)) {{\n\
             throw new Error('panic_fmt_dup double-encode or mismatch for ' + s + ': ' + JSON.stringify(captured));\n\
           }}\n\
         }}\n\
         console.log('OK');\n"
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node execution");
    assert!(
        out.status.success(),
        "node failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}
