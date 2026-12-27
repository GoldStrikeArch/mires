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
