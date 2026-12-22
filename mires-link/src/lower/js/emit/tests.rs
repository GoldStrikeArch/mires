#![allow(
    clippy::too_many_lines,
    reason = "unit tests build multi-block sentinel lowering fixtures inline"
)]

use mires_jir_ssa::repr::{BlockTarget, Func, FuncBuilder, OpKind, RCallee, RTerm, SwitchCase};
use mires_jsast::jsast;
use mires_object::item::JsName;
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AbiSignature, CallSemantic, ConstTree, DefinitionId, ItemId, Signature, TypeId,
};
use mires_object::jir::summary::ItemSummary;
use mires_object::jir::types::{
    FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, PinnedBoundary, PointerForm,
    TypeDescriptor, TypeKind, VariantDescriptor,
};
use mires_object::opts::{OptimizerConfig, Opts, Profile};

use crate::lower::fuse;
use crate::lower::js::JsCx;
use crate::plan::abi_flat::{AbiPlan, FlatResult, FlatSig, SentinelOkPayload, SentinelResultShape};

fn render_func(
    name: &str,
    func: &Func,
    interns: &Interns,
    abi: Option<&AbiPlan>,
    target_abi: Option<&FlatSig>,
) -> String {
    let opts = Opts::default()
        .with_optimizer(OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan = fuse::plan_raw(func, None, &interns.types, interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from(name), None);
    let active_abi = abi.map(|plan| crate::lower::ActiveAbi::new(plan).with_target(target_abi));
    let mut cx = JsCx::for_test(
        func,
        &plan,
        &interns.types,
        interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            phase: crate::lower::LoweringPhase::Final {
                abi: active_abi,
                bigints: None,
            },
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    let structured =
        crate::lower::structure::structure_raw(func, &plan, &interns.types).expect("structure");
    let (body, _tmps) = super::emit(&mut cx, structured.region).expect("emit");
    let params = func
        .params()
        .iter()
        .map(|v| plan.names.get(v).cloned().unwrap_or_default())
        .collect();
    let decl = jsast::function(name.to_owned(), params, body);
    jsast::stmt_to_string(&decl)
}

fn base_facts(id: TypeId) -> JsFacts {
    JsFacts {
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled: id,
        byte_element: false,
        shape: mires_object::jir::types::JsShape::Plain,
    }
}

#[test]
fn sentinel_niche_lowers_switch_const_and_aggregate_without_tag_objects() {
    let mut interns = Interns::new();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");

    let t_u32 = TypeId(1);
    let t_js = TypeId(2);
    let t_opt_js = TypeId(3);

    let mut u32_d = TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_u32),
    };
    u32_d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
        signed: false,
        width: mires_object::jir::types::IntWidth::W32,
    });
    interns.types.insert(u32_d);
    interns.types.insert(TypeDescriptor {
        id: t_js,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: PinnedBoundary::Host,
            kind: mires_object::jir::types::AdtKind::Opaque,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_js),
    });
    let mut opt_js = TypeDescriptor {
        id: t_opt_js,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 2,
            },
            args: vec![t_js],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_none,
                        fields: mires_object::index_vec::IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_some,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_js,
                            offset: 4,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::Direct(
                    mires_object::jir::types::IntWidth::W8,
                ),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_opt_js),
    };
    opt_js.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.types.insert(opt_js);
    interns.types.set_specialized_enum_repr(
        t_opt_js,
        mires_object::jir::types::SpecializedEnumRepr::SentinelNiche {
            none_variant: mires_object::jir::types::VariantIdx(0),
            some_variant: mires_object::jir::types::VariantIdx(1),
            some_field: mires_object::jir::types::FieldIdx(0),
        },
    );
    interns.types.set_sentinel_none(Some("$sn".to_owned()));

    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 10,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![t_opt_js],
            result: t_opt_js,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let p = b.param(t_opt_js, OriginId(0));
    let b_none = b.block();
    let b_some = b.block();
    let discr = b.op(
        FuncBuilder::ENTRY,
        OpKind::Discriminant(p),
        t_u32,
        OriginId(0),
    );
    b.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: discr,
            scrut_ty: t_u32,
            cases: vec![SwitchCase::bare(0, b_none)],
            default: BlockTarget::bare(b_some),
        },
    );
    let none_v = b.op(
        b_none,
        OpKind::Const(ConstTree::Variant {
            variant: mires_object::jir::types::VariantIdx(0),
            fields: Vec::new(),
        }),
        t_opt_js,
        OriginId(0),
    );
    b.terminate(b_none, RTerm::Return(Some(none_v)));
    let inner = b.op(
        b_some,
        OpKind::Field {
            base: p,
            variant: Some(1),
            field: 0,
        },
        t_js,
        OriginId(0),
    );
    let some_v = b.op(
        b_some,
        OpKind::Aggregate {
            ty: t_opt_js,
            variant: 1,
            active_field: None,
            fields: vec![inner],
        },
        t_opt_js,
        OriginId(0),
    );
    b.terminate(b_some, RTerm::Return(Some(some_v)));
    let func = b.finish();

    let js = render_func("id_opt_js", &func, &interns, None, None);
    assert!(js.contains("=== $sn"), "expected `=== $sn` in:\n{js}");
    assert!(
        js.contains("return $sn;"),
        "expected `return $sn;` in:\n{js}"
    );
    assert!(
        !js.contains("TAG"),
        "SentinelNiche must not emit TAG objects:\n{js}"
    );
}

#[test]
fn sentinel_result_lowers_recursive_invoke_zero_alloc_and_materializes_escaping_caller() {
    let mut interns = Interns::new();
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_f0 = interns.intern_str("_0");
    let s_eval = interns.intern_str("eval");

    let t_u32 = TypeId(1);
    let t_res = TypeId(2);
    let mut u32_d = TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_u32),
    };
    u32_d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
        signed: false,
        width: mires_object::jir::types::IntWidth::W32,
    });
    interns.types.insert(u32_d);
    let mut res_d = TypeDescriptor {
        id: t_res,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 20,
            },
            args: vec![t_u32, t_u32],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_ok,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_u32,
                            offset: 4,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_err,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_u32,
                            offset: 4,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::Direct(
                    mires_object::jir::types::IntWidth::W8,
                ),
                result_ok_variant: Some(mires_object::jir::types::VariantIdx(0)),
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap())
            .with_drop(mires_object::jir::types::DropKind::Structural),
        js: base_facts(t_res),
    };
    res_d.js.is_indirect = true;
    res_d.js.needs_clone = true;
    res_d.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.types.insert(res_d);
    interns.types.set_specialized_enum_repr(
        t_res,
        mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false },
    );

    let eval_id = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 30,
        },
        instantiation: 0,
    };
    let shape = SentinelResultShape {
        ty: t_res,
        ok_variant: 0,
        ok_payload: SentinelOkPayload::Single {
            field: 0,
            ty: t_u32,
        },
        err_variant: 1,
        err_field: Some((0, t_u32)),
    };
    let eval_sig = FlatSig {
        params: vec![None],
        result: Some(FlatResult::sentinel_result(t_res, shape)),
        spill: 1,
        returns_out_field: false,
    };
    let abi = AbiPlan::for_target_test(eval_id, JsName::new("eval".to_owned()), eval_sig.clone())
        .with_sentinel_err_test(JsName::new("$se".to_owned()));

    // Recursive `eval` with `RTerm::Invoke`, `?`, and block-param join before return.
    let mut eb = FuncBuilder::new(
        eval_id,
        Signature {
            arguments: vec![t_u32],
            result: t_res,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let x = eb.param(t_u32, OriginId(0));
    let b_rec = eb.block();
    let b_norm = eb.block();
    let b_unwind = eb.block();
    let b_ok = eb.block();
    let b_err = eb.block();
    let b_ret = eb.block();
    let p_ret = eb.block_param(b_ret, t_res, OriginId(0));
    eb.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: x,
            scrut_ty: t_u32,
            cases: vec![SwitchCase::bare(0, b_rec)],
            default: BlockTarget::bare(b_ret),
        },
    );
    // Fix up default arm cleanly via a separate base block.
    let b_base = eb.block();
    let base_ok = eb.op(
        b_base,
        OpKind::Aggregate {
            ty: t_res,
            variant: 0,
            active_field: None,
            fields: vec![x],
        },
        t_res,
        OriginId(0),
    );
    eb.terminate(b_base, RTerm::Goto(BlockTarget::new(b_ret, vec![base_ok])));
    eb.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: x,
            scrut_ty: t_u32,
            cases: vec![SwitchCase::bare(0, b_base)],
            default: BlockTarget::bare(b_rec),
        },
    );

    let sub = eb.invoke_op(
        b_rec,
        mires_jir_ssa::repr::CallLikeThrowingOpKind::Call {
            callee: RCallee::Direct {
                item: eval_id,
                link_name: s_eval,
            },
            args: vec![x],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        t_res,
        OriginId(0),
        BlockTarget::bare(b_norm),
        BlockTarget::bare(b_unwind),
    );
    eb.terminate(b_unwind, RTerm::Throw(None));
    let discr = eb.op(b_norm, OpKind::Discriminant(sub), t_u32, OriginId(0));
    eb.terminate(
        b_norm,
        RTerm::Switch {
            scrut: discr,
            scrut_ty: t_u32,
            cases: vec![SwitchCase::bare(0, b_ok)],
            default: BlockTarget::bare(b_err),
        },
    );
    let ok_v = eb.op(
        b_ok,
        OpKind::Field {
            base: sub,
            variant: Some(0),
            field: 0,
        },
        t_u32,
        OriginId(0),
    );
    let ret_ok = eb.op(
        b_ok,
        OpKind::Aggregate {
            ty: t_res,
            variant: 0,
            active_field: None,
            fields: vec![ok_v],
        },
        t_res,
        OriginId(0),
    );
    eb.terminate(b_ok, RTerm::Goto(BlockTarget::new(b_ret, vec![ret_ok])));
    let err_v = eb.op(
        b_err,
        OpKind::Field {
            base: sub,
            variant: Some(1),
            field: 0,
        },
        t_u32,
        OriginId(0),
    );
    let ret_err = eb.op(
        b_err,
        OpKind::Aggregate {
            ty: t_res,
            variant: 1,
            active_field: None,
            fields: vec![err_v],
        },
        t_res,
        OriginId(0),
    );
    eb.terminate(b_err, RTerm::Goto(BlockTarget::new(b_ret, vec![ret_err])));
    eb.terminate(b_ret, RTerm::Return(Some(p_ret)));
    let eval_func = eb.finish();

    let eval_js = render_func("eval", &eval_func, &interns, Some(&abi), Some(&eval_sig));
    assert!(
        eval_js.contains("try {"),
        "Invoke must stay guarded:\n{eval_js}"
    );
    assert!(
        eval_js.contains("=== $se"),
        "must test against $se:\n{eval_js}"
    );
    assert!(
        eval_js.contains("return $se;")
            || eval_js.contains("$r1 = void 0")
            || eval_js.contains("$r1 = undefined"),
        "must pass through $r1 via `return $se` or clear $r1 after capturing err:\n{eval_js}"
    );
    assert!(
        !eval_js.contains("TAG"),
        "recursive SentinelResult callee must emit ZERO {{ TAG }} allocations:\n{eval_js}"
    );

    // Escaping canonical wrapper calling `eval` (no `target_abi`).
    let mut wb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 31,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![t_u32],
            result: t_res,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let wx = wb.param(t_u32, OriginId(0));
    let wres = wb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: eval_id,
                link_name: s_eval,
            },
            args: vec![wx],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        t_res,
        OriginId(0),
    );
    wb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(wres)));
    let wrapper_func = wb.finish();

    let wrapper_js = render_func("wrapper", &wrapper_func, &interns, Some(&abi), None);
    assert!(
        wrapper_js.contains("=== $se"),
        "escaping caller must branch on $se:\n{wrapper_js}"
    );
    assert!(
        wrapper_js.contains("TAG: 0") && wrapper_js.contains("TAG: 1"),
        "escaping caller must materialize canonical Ok/Err objects:\n{wrapper_js}"
    );
    assert!(
        wrapper_js.contains("$r1 = void 0") || wrapper_js.contains("$r1 = undefined"),
        "escaping caller must clear $r1 on Err:\n{wrapper_js}"
    );
}

#[test]
fn uniform_gt4_int_tag_enum_pads_hidden_class_and_hoists_immutable_fieldless_singleton() {
    let mut interns = Interns::new();
    let s_f0 = interns.intern_str("_0");
    let s_f1 = interns.intern_str("_1");
    let v_names: Vec<_> = (0..5)
        .map(|i| interns.intern_str(&format!("V{i}")))
        .collect();
    let t_u32 = TypeId(1);
    let t_enum_immut = TypeId(2);
    let t_enum_mut = TypeId(3);

    interns.intern_type(TypeDescriptor {
        id: t_u32,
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
            peeled: t_u32,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Int(IntFacts {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            }),
        },
    });

    let mk_enum = |id: TypeId, hash: u64, needs_clone: bool| TypeDescriptor {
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
                variants: mires_object::index_vec::IndexVec::from(vec![
                    VariantDescriptor {
                        name: v_names[0],
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_u32,
                            offset: 4,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: v_names[1],
                        fields: mires_object::index_vec::IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_u32,
                                offset: 4,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_f1),
                                ty: t_u32,
                                offset: 8,
                            },
                        ]),
                        logical_discr: 1,
                    },
                    VariantDescriptor {
                        name: v_names[2],
                        fields: mires_object::index_vec::IndexVec::new(),
                        logical_discr: 2,
                    },
                    VariantDescriptor {
                        name: v_names[3],
                        fields: mires_object::index_vec::IndexVec::new(),
                        logical_discr: 3,
                    },
                    VariantDescriptor {
                        name: v_names[4],
                        fields: mires_object::index_vec::IndexVec::new(),
                        logical_discr: 4,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Enum(
                mires_object::jir::types::WireEnumRepr::Tag { fieldless: false },
            ),
        },
    };
    interns.intern_type(mk_enum(t_enum_immut, 40, false));
    interns.types.set_specialized_enum_repr(
        t_enum_immut,
        mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false },
    );
    interns.intern_type(mk_enum(t_enum_mut, 41, true));
    interns.types.set_specialized_enum_repr(
        t_enum_mut,
        mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false },
    );

    let build_fn = |enum_ty: TypeId, variant: u32, payload: bool| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 50 + u64::from(variant),
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_u32],
                result: enum_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let x = b.param(t_u32, OriginId(0));
        let agg = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: enum_ty,
                variant,
                active_field: None,
                fields: if payload { vec![x] } else { Vec::new() },
            },
            enum_ty,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(agg)));
        b.finish()
    };

    // 1. Mutable 5-variant enum pads both 1-field and fieldless variants to `{ TAG, _0, _1 }`
    //    and does NOT hoist a shared singleton.
    let mut_v0 = build_fn(t_enum_mut, 0, true);
    let mut_v2 = build_fn(t_enum_mut, 2, false);
    let js_mut_v0 = render_func("mut_v0", &mut_v0, &interns, None, None);
    let js_mut_v2 = render_func("mut_v2", &mut_v2, &interns, None, None);
    assert!(
        js_mut_v0.contains("TAG: 0")
            && js_mut_v0.contains("_0:")
            && js_mut_v0.contains("_1: undefined"),
        "1-field variant must be padded to uniform hidden class:\n{js_mut_v0}"
    );
    assert!(
        js_mut_v2.contains("TAG: 2")
            && js_mut_v2.contains("_0: undefined")
            && js_mut_v2.contains("_1: undefined"),
        "fieldless mutable variant must be padded inline:\n{js_mut_v2}"
    );

    // 2. Immutable 5-variant enum (`needs_clone = false`) with linked `items` hoists its
    //    padded fieldless variant into `hoisted_consts` as `$es_h...`.
    let immut_v2 = build_fn(t_enum_immut, 2, false);
    let mut items = crate::lower::js::host::ItemIndex::new();
    items.insert(
        immut_v2.item,
        crate::lower::js::host::ItemEntry {
            name: "immut_v2".to_owned(),
            params: Some(1),
            result: Some(t_enum_immut),
            arguments: vec![t_u32],
            caller_location: false,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: None,
        },
    );
    let opts = Opts::default()
        .with_optimizer(OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan = fuse::plan_raw(&immut_v2, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("immut_v2"), None);
    let _plans_2 = crate::lower::WholeProgramPlans {
        items: &items,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = JsCx::for_test(
        &immut_v2,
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
    let expr = cx
        .op_expr(
            &immut_v2.blocks[FuncBuilder::ENTRY].plain_ops[0],
            mires_jir_ssa::repr::ValueId(1),
        )
        .expect("lower immut_v2");
    let rendered = jsast::expr_to_string(&expr);
    assert!(
        rendered.starts_with("$es_h"),
        "expected hoisted fieldless singleton ident, got: {rendered}"
    );
    let hoisted = cx.take_hoisted_consts();
    assert_eq!(hoisted.len(), 1);
    let init_js = jsast::expr_to_string(hoisted.values().next().unwrap());
    assert!(
        init_js.contains("TAG: 2")
            && init_js.contains("_0: undefined")
            && init_js.contains("_1: undefined"),
        "hoisted singleton must carry uniform padded hidden class: {init_js}"
    );
}

#[test]
fn uniform_2_variant_int_tag_pads_const_aggregate_hoists_singleton_and_trims_dispatch() {
    let mut interns = Interns::new();
    let s_f0 = interns.intern_str("_0");
    let s_f1 = interns.intern_str("_1");
    let v_some = interns.intern_str("Pair");
    let v_none = interns.intern_str("None");
    let t_u32 = TypeId(1);
    let t_enum2 = TypeId(2);
    let t_arr2 = TypeId(3);

    interns.intern_type(TypeDescriptor {
        id: t_u32,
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
            peeled: t_u32,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Int(IntFacts {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            }),
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_enum2,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 60,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    VariantDescriptor {
                        name: v_some,
                        fields: mires_object::index_vec::IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_u32,
                                offset: 4,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_f1),
                                ty: t_u32,
                                offset: 8,
                            },
                        ]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: v_none,
                        fields: mires_object::index_vec::IndexVec::new(),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_enum2,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Enum(
                mires_object::jir::types::WireEnumRepr::Tag { fieldless: false },
            ),
        },
    });
    interns.types.set_specialized_enum_repr(
        t_enum2,
        mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false },
    );
    interns.intern_type(TypeDescriptor {
        id: t_arr2,
        name: None,
        kind: TypeKind::Array {
            element: t_enum2,
            length: 2,
        },
        layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_arr2,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
        },
    });

    // 1. Nested `ConstTree::Aggregate([Variant(0, [1, 2]), Variant(1, [])])` pads variant 1.
    let mut b_const = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 61,
            },
            instantiation: 0,
        },
        Signature {
            arguments: Vec::new(),
            result: t_arr2,
            abi: AbiSignature::default(),
        },
    );
    let c_arr = b_const.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Aggregate(vec![
            ConstTree::Variant {
                variant: mires_object::jir::types::VariantIdx(0),
                fields: vec![
                    ConstTree::Scalar {
                        bits: 1,
                        width: mires_object::jir::types::IntWidth::W32,
                    },
                    ConstTree::Scalar {
                        bits: 2,
                        width: mires_object::jir::types::IntWidth::W32,
                    },
                ],
            },
            ConstTree::Variant {
                variant: mires_object::jir::types::VariantIdx(1),
                fields: Vec::new(),
            },
        ])),
        t_arr2,
        OriginId(0),
    );
    b_const.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c_arr)));
    let f_const = b_const.finish();
    let js_const = render_func("const_arr", &f_const, &interns, None, None);
    assert!(
        js_const.contains("{ TAG: 0, _0: 1, _1: 2 }")
            && js_const.contains("{ TAG: 1, _0: undefined, _1: undefined }"),
        "nested ConstTree::Aggregate enum variant must be uniformly padded:\n{js_const}"
    );

    // 2. 2-variant deeply immutable (`!needs_clone`) fieldless variant hoists to `$es_h...`.
    let mut b_hoist = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 62,
            },
            instantiation: 0,
        },
        Signature {
            arguments: Vec::new(),
            result: t_enum2,
            abi: AbiSignature::default(),
        },
    );
    let agg_none = b_hoist.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: t_enum2,
            variant: 1,
            active_field: None,
            fields: Vec::new(),
        },
        t_enum2,
        OriginId(0),
    );
    b_hoist.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(agg_none)));
    let f_hoist = b_hoist.finish();
    let mut items = crate::lower::js::host::ItemIndex::new();
    items.insert(
        f_hoist.item,
        crate::lower::js::host::ItemEntry {
            name: "hoist2".to_owned(),
            params: Some(0),
            result: Some(t_enum2),
            arguments: Vec::new(),
            caller_location: false,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: None,
        },
    );
    let opt_opts = Opts::default()
        .with_optimizer(OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan_h = fuse::plan_raw(&f_hoist, None, &interns.types, &interns, &opt_opts);
    let summary = ItemSummary::synthetic_available(JsName::from("hoist2"), None);
    let _plans_3 = crate::lower::WholeProgramPlans {
        items: &items,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = JsCx::for_test(
        &f_hoist,
        &plan_h,
        &interns.types,
        &interns,
        &opt_opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_3,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    let expr = cx
        .op_expr(&f_hoist.blocks[FuncBuilder::ENTRY].plain_ops[0], agg_none)
        .expect("lower hoist2");
    assert!(
        jsast::expr_to_string(&expr).starts_with("$es_h"),
        "2-variant immutable IntTag fieldless variant must hoist: {}",
        jsast::expr_to_string(&expr)
    );

    // 3. `Region::Dispatch` trims default throw under optimization and preserves full message unoptimized.
    let mk_dispatch = || structurizer::Region::Dispatch {
        sel: structurizer::SelId(0),
        label: None,
        cases: vec![(
            structurizer::CaseId::ENTRY,
            structurizer::Region::Break(None),
        )],
        trailing_break: true,
    };
    let (opt_stmts, _) = super::emit(&mut cx, mk_dispatch()).expect("emit opt");
    let opt_js = jsast::program_to_string(&opt_stmts);
    assert!(
        opt_js.contains("throw __rt.js_abort(\"bad block\");"),
        "optimized dispatch must emit trimmed js_abort: {opt_js}"
    );

    let unopt_opts = Opts::default();
    let mut cx_unopt = JsCx::for_test(
        &f_hoist,
        &plan_h,
        &interns.types,
        &interns,
        &unopt_opts,
        &summary,
        crate::lower::js::TestLowerConfig::default(),
    );
    let (unopt_stmts, _) = super::emit(&mut cx_unopt, mk_dispatch()).expect("emit unopt");
    let unopt_js = jsast::program_to_string(&unopt_stmts);
    assert!(
        unopt_js.contains("throw new Error(\"mires: bad block \" + $s0);"),
        "unoptimized dispatch must preserve Error message: {unopt_js}"
    );
}

fn render_and_verify_func(
    name: &str,
    func: &Func,
    interns: &Interns,
    abi: Option<&AbiPlan>,
    target_abi: Option<&FlatSig>,
) -> String {
    use std::collections::BTreeSet;

    let opts = Opts::default()
        .with_optimizer(OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan = fuse::plan_raw(func, None, &interns.types, interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from(name), None);
    let active_abi = abi.map(|plan| crate::lower::ActiveAbi::new(plan).with_target(target_abi));
    let mut cx = JsCx::for_test(
        func,
        &plan,
        &interns.types,
        interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            phase: crate::lower::LoweringPhase::Final {
                abi: active_abi,
                bigints: None,
            },
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    let structured =
        crate::lower::structure::structure_raw(func, &plan, &interns.types).expect("structure");
    let (emitted, tmps) = super::emit(&mut cx, structured.region).expect("emit");
    let params: Vec<String> = func
        .params()
        .iter()
        .map(|v| plan.names.get(v).cloned().unwrap_or_default())
        .collect();
    let param_set: BTreeSet<&str> = params.iter().map(String::as_str).collect();
    let mut decl_names: BTreeSet<String> = BTreeSet::new();
    for (&v, local) in &plan.names {
        if param_set.contains(local.as_str()) {
            continue;
        }
        if plan.physical_slices.contains(&v) {
            decl_names.insert(format!("{local}$buf"));
            decl_names.insert(format!("{local}$off"));
            decl_names.insert(format!("{local}$len"));
        } else if plan.physical_slots.contains(&v) {
            decl_names.insert(format!("{local}$buf"));
            decl_names.insert(format!("{local}$off"));
        } else {
            decl_names.insert(local.clone());
        }
    }
    for name in &plan.copy_temps {
        decl_names.insert(name.clone());
    }
    if let Some(invoke) = &plan.invoke {
        for name in invoke.declared_locals() {
            decl_names.insert(name.to_owned());
        }
    }
    for t in cx.temps() {
        decl_names.insert(t);
    }
    for t in tmps {
        decl_names.insert(t);
    }
    let mut body = Vec::with_capacity(decl_names.len() + emitted.len());
    for local in decl_names {
        body.push(jsast::let_uninit(local));
    }
    body.extend(emitted);
    let decl = jsast::function(name.to_owned(), params, body);
    let spills = active_abi.map_or(&[][..], crate::lower::ActiveAbi::spills);
    let mut known_globals: BTreeSet<&str> = BTreeSet::new();
    for spill in spills {
        known_globals.insert(spill.as_str());
    }
    let sentinel_err = active_abi.and_then(crate::lower::ActiveAbi::sentinel_err_name);
    if let Some(se) = sentinel_err {
        known_globals.insert(se.as_str());
    }
    known_globals.insert("$sn");
    let cfg = crate::lower::js::verify_ast::VerifyConfig {
        spills,
        spills_exact: true,
        sentinel_err: sentinel_err.map(JsName::as_str),
        known_globals,
    };
    if let Err(errors) = crate::lower::js::verify_ast::verify_decl(&decl, &cfg) {
        panic!(
            "verify_ast failed for `{name}`:\n{}\nJS:\n{}",
            crate::lower::js::verify_ast::format_errors(&errors),
            jsast::stmt_to_string(&decl)
        );
    }
    jsast::stmt_to_string(&decl)
}

#[test]
fn track_b_all_zst_sentinel_lowers_with_zero_spills_and_passes_verify_ast() {
    let mut interns = Interns::new();
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_f0 = interns.intern_str("_0");
    let s_fmt = interns.intern_str("write_fmt");

    let t_u32 = TypeId(1);
    let t_unit = TypeId(2);
    let t_res = TypeId(3);
    let mut u32_d = TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_u32),
    };
    u32_d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
        signed: false,
        width: mires_object::jir::types::IntWidth::W32,
    });
    interns.types.insert(u32_d);
    interns.types.insert(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: base_facts(t_unit),
    });
    let mut res_d = TypeDescriptor {
        id: t_res,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 70,
            },
            args: vec![t_unit, t_unit],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_ok,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_unit,
                            offset: 0,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_err,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_unit,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::Direct(
                    mires_object::jir::types::IntWidth::W8,
                ),
                result_ok_variant: Some(mires_object::jir::types::VariantIdx(0)),
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: base_facts(t_res),
    };
    res_d.js.is_indirect = true;
    res_d.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.types.insert(res_d);

    let shape = SentinelResultShape {
        ty: t_res,
        ok_variant: 0,
        ok_payload: SentinelOkPayload::Zst,
        err_variant: 1,
        err_field: None,
    };
    let fmt_id = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 71,
        },
        instantiation: 0,
    };
    let fmt_sig = FlatSig {
        params: vec![None],
        result: Some(FlatResult::sentinel_result(t_res, shape)),
        spill: 0,
        returns_out_field: false,
    };
    let abi =
        AbiPlan::for_target_test(fmt_id, JsName::new("write_fmt".to_owned()), fmt_sig.clone())
            .with_sentinel_err_test(JsName::new("$se".to_owned()));

    let mut fb = FuncBuilder::new(
        fmt_id,
        Signature {
            arguments: vec![t_u32],
            result: t_res,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let x = fb.param(t_u32, OriginId(0));
    let b_ok = fb.block();
    let b_err = fb.block();
    fb.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: x,
            scrut_ty: t_u32,
            cases: vec![SwitchCase::bare(0, b_ok)],
            default: BlockTarget::bare(b_err),
        },
    );
    let u0 = fb.op(b_ok, OpKind::Const(ConstTree::Unit), t_unit, OriginId(0));
    let ok = fb.op(
        b_ok,
        OpKind::Aggregate {
            ty: t_res,
            variant: 0,
            active_field: None,
            fields: vec![u0],
        },
        t_res,
        OriginId(0),
    );
    fb.terminate(b_ok, RTerm::Return(Some(ok)));
    let u1 = fb.op(b_err, OpKind::Const(ConstTree::Unit), t_unit, OriginId(0));
    let err = fb.op(
        b_err,
        OpKind::Aggregate {
            ty: t_res,
            variant: 1,
            active_field: None,
            fields: vec![u1],
        },
        t_res,
        OriginId(0),
    );
    fb.terminate(b_err, RTerm::Return(Some(err)));
    let fmt_func = fb.finish();

    // Escaping caller calling `write_fmt`.
    let mut wb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 72,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![t_u32],
            result: t_res,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let wx = wb.param(t_u32, OriginId(0));
    let wres = wb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: fmt_id,
                link_name: s_fmt,
            },
            args: vec![wx],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        t_res,
        OriginId(0),
    );
    wb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(wres)));
    let wrap_func = wb.finish();

    let callee_js =
        render_and_verify_func("write_fmt", &fmt_func, &interns, Some(&abi), Some(&fmt_sig));
    assert!(
        callee_js.contains("return $se;"),
        "expected `return $se;`:\n{callee_js}"
    );
    assert!(
        !callee_js.contains("$r1"),
        "all-ZST sentinel must not touch $r1:\n{callee_js}"
    );
    assert!(
        !callee_js.contains("TAG"),
        "all-ZST sentinel callee must not allocate:\n{callee_js}"
    );

    let wrap_js = render_and_verify_func("wrap_fmt", &wrap_func, &interns, Some(&abi), None);
    assert!(
        wrap_js.contains("=== $se"),
        "escaping caller must test === $se:\n{wrap_js}"
    );
    assert!(
        !wrap_js.contains("$r1"),
        "all-ZST escaping caller must not touch $r1:\n{wrap_js}"
    );
    assert!(
        wrap_js.contains("TAG: \"Ok\"") && wrap_js.contains("TAG: \"Err\""),
        "escaping caller must materialize Ok/Err objects:\n{wrap_js}"
    );
}

#[test]
fn track_b_niche_product_invoke_and_escaping_caller_pass_verify_ast() {
    use crate::plan::abi_flat::{
        LaneComponent, NichePayloadShape, NicheProductResultShape, ProductNode,
    };

    let mut interns = Interns::new();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_step = interns.intern_str("next_slice");

    let t_u32 = TypeId(1);
    let t_slice = TypeId(2);
    let t_ref_slice = TypeId(3);
    let t_opt_slice = TypeId(4);
    let mut u32_d = TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_u32),
    };
    u32_d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
        signed: false,
        width: mires_object::jir::types::IntWidth::W32,
    });
    interns.types.insert(u32_d);
    let mut sl_d = TypeDescriptor {
        id: t_slice,
        name: None,
        kind: TypeKind::Slice(t_u32),
        layout: LayoutFacts::unknown(false),
        js: base_facts(t_slice),
    };
    sl_d.js.is_indirect = true;
    interns.types.insert(sl_d);
    let mut ref_sl_d = TypeDescriptor {
        id: t_ref_slice,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_slice,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_ref_slice),
    };
    ref_sl_d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(ref_sl_d);
    let mut opt_d = TypeDescriptor {
        id: t_opt_slice,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 80,
            },
            args: vec![t_ref_slice],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_none,
                        fields: mires_object::index_vec::IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_some,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_ref_slice,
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
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_opt_slice),
    };
    opt_d.js.is_indirect = true;
    opt_d.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.types.insert(opt_d);
    interns.types.set_specialized_enum_repr(
        t_opt_slice,
        mires_object::jir::types::SpecializedEnumRepr::NullNiche {
            none_variant: mires_object::jir::types::VariantIdx(0),
            some_variant: mires_object::jir::types::VariantIdx(1),
        },
    );

    let shape = NicheProductResultShape {
        ty: t_opt_slice,
        none_variant: 0,
        some_variant: 1,
        some_field: 0,
        payload: NichePayloadShape::Product(ProductNode::Leaf {
            ty: t_ref_slice,
            components: vec![
                LaneComponent::Buffer,
                LaneComponent::Offset,
                LaneComponent::Length,
            ],
        }),
    };
    let step_id = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 81,
        },
        instantiation: 0,
    };
    let step_sig = FlatSig {
        params: vec![None],
        result: Some(FlatResult::niche_product_result(t_opt_slice, shape)),
        spill: 2,
        returns_out_field: false,
    };
    let abi = AbiPlan::for_target_test(
        step_id,
        JsName::new("next_slice".to_owned()),
        step_sig.clone(),
    )
    .with_sentinel_err_test(JsName::new("$se".to_owned()));

    // Recursive `next_slice(n)` using `RTerm::Invoke`, unboxed branch, and virtual return.
    let mut sb = FuncBuilder::new(
        step_id,
        Signature {
            arguments: vec![t_u32],
            result: t_opt_slice,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let n = sb.param(t_u32, OriginId(0));
    let b_none = sb.block();
    let b_rec = sb.block();
    let b_norm = sb.block();
    let b_unw = sb.block();
    let b_is_none = sb.block();
    let b_is_some = sb.block();
    sb.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: n,
            scrut_ty: t_u32,
            cases: vec![SwitchCase::bare(0, b_none)],
            default: BlockTarget::bare(b_rec),
        },
    );
    let none_v = sb.op(
        b_none,
        OpKind::Const(ConstTree::Variant {
            variant: mires_object::jir::types::VariantIdx(0),
            fields: Vec::new(),
        }),
        t_opt_slice,
        OriginId(0),
    );
    sb.terminate(b_none, RTerm::Return(Some(none_v)));

    let sub = sb.invoke_op(
        b_rec,
        mires_jir_ssa::repr::CallLikeThrowingOpKind::Call {
            callee: RCallee::Direct {
                item: step_id,
                link_name: s_step,
            },
            args: vec![n],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        t_opt_slice,
        OriginId(0),
        BlockTarget::bare(b_norm),
        BlockTarget::bare(b_unw),
    );
    sb.terminate(b_unw, RTerm::Throw(None));
    let discr = sb.op(b_norm, OpKind::Discriminant(sub), t_u32, OriginId(0));
    sb.terminate(
        b_norm,
        RTerm::Switch {
            scrut: discr,
            scrut_ty: t_u32,
            cases: vec![SwitchCase::bare(0, b_is_none)],
            default: BlockTarget::bare(b_is_some),
        },
    );
    let empty_sl = sb.op(
        b_is_none,
        OpKind::Const(ConstTree::Slice(Vec::new())),
        t_ref_slice,
        OriginId(0),
    );
    let some_empty = sb.op(
        b_is_none,
        OpKind::Aggregate {
            ty: t_opt_slice,
            variant: 1,
            active_field: None,
            fields: vec![empty_sl],
        },
        t_opt_slice,
        OriginId(0),
    );
    sb.terminate(b_is_none, RTerm::Return(Some(some_empty)));

    let sl = sb.op(
        b_is_some,
        OpKind::Field {
            base: sub,
            variant: Some(1),
            field: 0,
        },
        t_ref_slice,
        OriginId(0),
    );
    let ret_some = sb.op(
        b_is_some,
        OpKind::Aggregate {
            ty: t_opt_slice,
            variant: 1,
            active_field: None,
            fields: vec![sl],
        },
        t_opt_slice,
        OriginId(0),
    );
    sb.terminate(b_is_some, RTerm::Return(Some(ret_some)));
    let step_func = sb.finish();

    // Escaping caller materializing canonical `null` / `{ $b, $o, $l }`.
    let mut eb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 82,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![t_u32],
            result: t_opt_slice,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let ex = eb.param(t_u32, OriginId(0));
    let eres = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: step_id,
                link_name: s_step,
            },
            args: vec![ex],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        t_opt_slice,
        OriginId(0),
    );
    eb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(eres)));
    let esc_func = eb.finish();

    let step_js = render_and_verify_func(
        "next_slice",
        &step_func,
        &interns,
        Some(&abi),
        Some(&step_sig),
    );
    assert!(
        step_js.contains("try {"),
        "Invoke must stay inside try:\n{step_js}"
    );
    assert!(
        step_js.contains("!== $se"),
        "must capture spills under !== $se:\n{step_js}"
    );
    assert!(
        step_js.contains("return $se;"),
        "None must return $se:\n{step_js}"
    );
    assert!(
        !step_js.contains("$b:"),
        "unboxed NicheProduct callee must emit ZERO slice object literals:\n{step_js}"
    );

    let esc_js = render_and_verify_func("esc_slice", &esc_func, &interns, Some(&abi), None);
    assert!(
        esc_js.contains("=== $se"),
        "escaping caller must branch on === $se:\n{esc_js}"
    );
    assert!(
        esc_js.contains("null"),
        "NullNiche escaping caller must materialize null:\n{esc_js}"
    );
    assert!(
        esc_js.contains("$b:"),
        "escaping caller must materialize slice object:\n{esc_js}"
    );
}

#[test]
fn track_b_slice_result_lowers_unboxed_and_escaping_callers_and_passes_verify_ast() {
    let mut interns = Interns::new();
    let s_get = interns.intern_str("as_slice");

    let t_u32 = TypeId(1);
    let t_slice = TypeId(2);
    let t_ref_slice = TypeId(3);
    let mut u32_d = TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_u32),
    };
    u32_d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
        signed: false,
        width: mires_object::jir::types::IntWidth::W32,
    });
    interns.types.insert(u32_d);
    let mut sl_d = TypeDescriptor {
        id: t_slice,
        name: None,
        kind: TypeKind::Slice(t_u32),
        layout: LayoutFacts::unknown(false),
        js: base_facts(t_slice),
    };
    sl_d.js.is_indirect = true;
    interns.types.insert(sl_d);
    let mut ref_sl_d = TypeDescriptor {
        id: t_ref_slice,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_slice,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_ref_slice),
    };
    ref_sl_d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(ref_sl_d);

    let get_id = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 90,
        },
        instantiation: 0,
    };
    let get_sig = FlatSig {
        params: vec![None],
        result: Some(FlatResult::slice_result(t_ref_slice, true)),
        spill: 1,
        returns_out_field: false,
    };
    let abi = AbiPlan::for_target_test(get_id, JsName::new("as_slice".to_owned()), get_sig.clone());

    let mut gb = FuncBuilder::new(
        get_id,
        Signature {
            arguments: vec![t_u32],
            result: t_ref_slice,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let _p = gb.param(t_u32, OriginId(0));
    let sl = gb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Slice(Vec::new())),
        t_ref_slice,
        OriginId(0),
    );
    gb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sl)));
    let get_func = gb.finish();

    // Unboxed caller reading `.len()` with zero slice object allocation.
    let mut ub = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 91,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![t_u32],
            result: t_u32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let ux = ub.param(t_u32, OriginId(0));
    let usl = ub.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: get_id,
                link_name: s_get,
            },
            args: vec![ux],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        t_ref_slice,
        OriginId(0),
    );
    let ulen = ub.op(
        FuncBuilder::ENTRY,
        OpKind::Unary {
            op: mires_object::jir::semantic::UnaryOp::PtrMetadata,
            v: usl,
            ty: t_ref_slice,
        },
        t_u32,
        OriginId(0),
    );
    ub.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ulen)));
    let unboxed_func = ub.finish();

    // Escaping caller materializing `{ $b, $o: 0, $l }` once.
    let mut eb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 92,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![t_u32],
            result: t_ref_slice,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let ex = eb.param(t_u32, OriginId(0));
    let esl = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: get_id,
                link_name: s_get,
            },
            args: vec![ex],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        t_ref_slice,
        OriginId(0),
    );
    eb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(esl)));
    let escaping_func = eb.finish();

    let callee_js =
        render_and_verify_func("as_slice", &get_func, &interns, Some(&abi), Some(&get_sig));
    assert!(
        callee_js.contains("$r1 ="),
        "zero-offset slice callee must write len to $r1:\n{callee_js}"
    );
    assert!(
        !callee_js.contains("$r2"),
        "zero-offset slice callee must not use $r2:\n{callee_js}"
    );

    let unboxed_js = render_and_verify_func("read_len", &unboxed_func, &interns, Some(&abi), None);
    assert!(
        !unboxed_js.contains("$b:"),
        "unboxed slice caller must not allocate a slice object:\n{unboxed_js}"
    );

    let esc_js = render_and_verify_func("escape_slice", &escaping_func, &interns, Some(&abi), None);
    assert!(
        esc_js.contains("$b:") && esc_js.contains("$o: 0") && esc_js.contains("$l:"),
        "escaping zero-offset slice caller must materialize canonical slice with $o: 0:\n{esc_js}"
    );
}

#[test]
fn transparent_i64_field_read_stays_in_pair_lanes_without_bigint_roundtrip() {
    use mires_object::jir::semantic::BinaryOp;
    use mires_object::jir::types::{FieldDescriptor, IntFacts, IntWidth, TransparentField};
    use std::num::NonZeroU64;

    let mut interns = Interns::new();
    let t_u64 = TypeId(1);
    let t_wrap = TypeId(2);
    let wrap_name = interns.intern_str("Group64");

    let mut u64_js = JsFacts {
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled: t_u64,
        byte_element: false,
        shape: mires_object::jir::types::JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W64,
        }),
    };
    interns.types.insert(TypeDescriptor {
        id: t_u64,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
        js: u64_js.clone(),
    });
    u64_js.transparent = Some(TransparentField {
        field: mires_object::jir::types::FieldIdx(0),
        ty: t_u64,
    });
    interns.types.insert(TypeDescriptor {
        id: t_wrap,
        name: Some(wrap_name),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 505,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: wrap_name,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: t_u64,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
        js: u64_js,
    });

    // `fn unwrap_and_add(g: Group64) -> u64 { g.0.wrapping_add(1) }`
    let mut fb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 506,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![t_wrap],
            result: t_u64,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let p_g = fb.param(t_wrap, OriginId(0));
    let v_inner = fb.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: p_g,
            variant: None,
            field: 0,
        },
        t_u64,
        OriginId(0),
    );
    let v_one = fb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
            bits: 1,
            width: mires_object::jir::types::IntWidth::W64,
        }),
        t_u64,
        OriginId(0),
    );
    let v_sum = fb.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: v_inner,
            r: v_one,
            ty: t_u64,
        },
        t_u64,
        OriginId(0),
    );
    fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v_sum)));
    let func = fb.finish();

    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let region = crate::lower::structure::structure_raw(&func, &plan, &interns.types)
        .expect("structure must succeed")
        .region;
    let name = JsName::from("unwrap_and_add");
    let summary = ItemSummary::synthetic_available(name.clone(), None);
    let body = mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
        item: func.item,
        locals: mires_object::index_vec::IndexVec::new(),
        blocks: mires_object::index_vec::IndexVec::new(),
        semantic: mires_object::jir::semantic::BodySemantic::Ordinary,
        signature: func.sig.clone(),
    });
    let _plans_1 = crate::lower::WholeProgramPlans {
        items: super::super::host::EMPTY_ITEMS,
        drop_glue: super::super::host::EMPTY_DROP_GLUE,
        vtables: &super::super::unsize::EMPTY_VTABLES,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = crate::lower::LowerInput {
        name: &name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns: &interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::Bytes,
        origin_object: None,
        plans: &_plans_1,
        ascii: None,
    };
    let lowered = super::super::function::lower_raw(
        &input,
        &func,
        &plan,
        region,
        crate::lower::LoweringPhase::SizeProbe,
    )
    .expect("function::lower must succeed");
    let js = jsast::stmt_to_string(&lowered.decl);
    // Param unpacks once into `($v0$lo, $v0$hi)` and return repacks once; reading `g.0`
    // MUST NOT introduce an intermediate `BigInt(` pack/unpack roundtrip.
    assert_eq!(
        js.matches("BigInt(").count(),
        2,
        "transparent i64 OpKind::Field must stay in (lo, hi) pair lanes with only return pack:\n{js}"
    );
    assert_eq!(
        js.matches("BigInt.asIntN(32").count(),
        2,
        "expected only the single param entry unpack (lo + hi), no field-read re-unpack:\n{js}"
    );
}

#[test]
fn boxed_cell_inits_sinks_cold_panic_and_branch_cells_while_hoisting_loop_carried() {
    use crate::jir::CallerLocation;
    use crate::lower::plan::NO_ORIGIN;
    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, OpKind, RCallee, RTerm, Root, SwitchCase};
    use mires_object::item::ItemSummary;
    use mires_object::jir::semantic::{
        AbiSignature, CallSemantic, ConstTree, DefinitionId, ItemId, Signature,
    };
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeKind,
    };

    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let bool_ty = TypeId(2);
    let unit_ty = TypeId(3);
    let ref_u32 = TypeId(4);
    let raw_u32 = TypeId(5);
    let align1 = std::num::NonZeroU64::new(1).expect("non-zero");
    let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
    let align8 = std::num::NonZeroU64::new(8).expect("non-zero");

    let mk_js = |id: TypeId| JsFacts {
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled: id,
        byte_element: false,
        shape: mires_object::jir::types::JsShape::Plain,
    };
    let mut u32_js = mk_js(u32_ty);
    u32_js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.intern_type(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, align4),
        js: u32_js,
    });
    interns.intern_type(TypeDescriptor {
        id: bool_ty,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, align1),
        js: mk_js(bool_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: mk_js(unit_ty),
    });
    let mut ref_js = mk_js(ref_u32);
    ref_js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
    interns.intern_type(TypeDescriptor {
        id: ref_u32,
        name: None,
        kind: TypeKind::Reference {
            mutable: false,
            pointee: u32_ty,
        },
        layout: LayoutFacts::sized(8, align8),
        js: ref_js,
    });
    let mut raw_js = mk_js(raw_u32);
    raw_js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
    interns.intern_type(TypeDescriptor {
        id: raw_u32,
        name: None,
        kind: TypeKind::RawPointer {
            mutable: true,
            pointee: u32_ty,
        },
        layout: LayoutFacts::sized(8, align8),
        js: raw_js,
    });

    let use_fn_str = interns.intern_str("use_box");
    let panic_fn_str = interns.intern_str("panic_box");
    let sig = Signature {
        arguments: vec![bool_ty, u32_ty],
        result: unit_ty,
        abi: AbiSignature {
            parameters: 2,
            ..AbiSignature::default()
        },
    };
    let mut fb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 99,
            },
            instantiation: 0,
        },
        sig,
    );
    let cond = fb.param(bool_ty, NO_ORIGIN);
    let val = fb.param(u32_ty, NO_ORIGIN);
    let dead_cell = fb.cell(u32_ty, true, NO_ORIGIN);
    let cold_cell = fb.cell(u32_ty, true, NO_ORIGIN);
    let hot_cell = fb.cell(u32_ty, true, NO_ORIGIN);
    let raw_store_cell = fb.cell(u32_ty, true, NO_ORIGIN);

    let entry = FuncBuilder::ENTRY;
    fb.effect(entry, OpKind::CellAlloc(dead_cell), NO_ORIGIN);
    fb.effect(entry, OpKind::CellAlloc(cold_cell), NO_ORIGIN);
    fb.effect(entry, OpKind::CellAlloc(hot_cell), NO_ORIGIN);
    fb.effect(entry, OpKind::CellAlloc(raw_store_cell), NO_ORIGIN);

    let header = fb.block();
    let panic_bb = fb.block();
    let body = fb.block();
    let exit = fb.block();
    fb.terminate(entry, RTerm::Goto(BlockTarget::bare(header)));

    fb.terminate(
        header,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: bool_ty,
            cases: vec![SwitchCase::bare(1, panic_bb)],
            default: BlockTarget::bare(body),
        },
    );

    // Cold diverging panic block inside the loop: `cold_cell` must sink and fold to `c = [val]`.
    fb.effect(
        panic_bb,
        OpKind::CellStore {
            cell: cold_cell,
            v: val,
        },
        NO_ORIGIN,
    );
    let cold_ref = fb.op(
        panic_bb,
        OpKind::BorrowView {
            root: Root::Cell(cold_cell),
            path: Vec::new(),
            mutable: false,
        },
        ref_u32,
        NO_ORIGIN,
    );
    fb.effect(
        panic_bb,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 100,
                    },
                    instantiation: 0,
                },
                link_name: panic_fn_str,
            },
            semantic: CallSemantic::Ordinary,
            args: vec![cold_ref],
            track_caller: CallerLocation::None,
        },
        NO_ORIGIN,
    );
    fb.terminate(panic_bb, RTerm::Unreachable);

    // Loop body (`in_cycle == true`): `hot_cell` must stay hoisted in prelude (`= []`).
    fb.effect(
        body,
        OpKind::CellStore {
            cell: hot_cell,
            v: val,
        },
        NO_ORIGIN,
    );
    let hot_ref = fb.op(
        body,
        OpKind::BorrowView {
            root: Root::Cell(hot_cell),
            path: Vec::new(),
            mutable: false,
        },
        ref_u32,
        NO_ORIGIN,
    );
    fb.effect(
        body,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 101,
                    },
                    instantiation: 0,
                },
                link_name: use_fn_str,
            },
            semantic: CallSemantic::Ordinary,
            args: vec![hot_ref],
            track_caller: CallerLocation::None,
        },
        NO_ORIGIN,
    );
    fb.terminate(
        body,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: bool_ty,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(header),
        },
    );

    // Post-loop exit block (`in_cycle == false`): `raw_store_cell` has a `RawView` AFTER its
    // dominating first `CellStore`, so it must still sink and fold to `c = [val]`.
    fb.effect(
        exit,
        OpKind::CellStore {
            cell: raw_store_cell,
            v: val,
        },
        NO_ORIGIN,
    );
    let raw_ptr = fb.op(
        exit,
        OpKind::RawView {
            root: Root::Cell(raw_store_cell),
            path: Vec::new(),
            mutable: true,
        },
        raw_u32,
        NO_ORIGIN,
    );
    fb.effect(
        exit,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 102,
                    },
                    instantiation: 0,
                },
                link_name: use_fn_str,
            },
            semantic: CallSemantic::Ordinary,
            args: vec![raw_ptr],
            track_caller: CallerLocation::None,
        },
        NO_ORIGIN,
    );
    let unit = fb.op(exit, OpKind::Const(ConstTree::Unit), unit_ty, NO_ORIGIN);
    fb.terminate(exit, RTerm::Return(Some(unit)));

    let func = fb.finish();
    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let region = crate::lower::structure::structure_raw(&func, &plan, &interns.types)
        .expect("structure must succeed")
        .region;
    let name = JsName::from("boxed_cell_placement");
    let summary = ItemSummary::synthetic_available(name.clone(), None);
    let body_item =
        mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
            item: func.item,
            locals: mires_object::index_vec::IndexVec::new(),
            blocks: mires_object::index_vec::IndexVec::new(),
            semantic: mires_object::jir::semantic::BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
    let _plans_2 = crate::lower::WholeProgramPlans {
        items: super::super::host::EMPTY_ITEMS,
        drop_glue: super::super::host::EMPTY_DROP_GLUE,
        vtables: &super::super::unsize::EMPTY_VTABLES,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = crate::lower::LowerInput {
        name: &name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body_item),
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
    let lowered = super::super::function::lower_raw(
        &input,
        &func,
        &plan,
        region,
        crate::lower::LoweringPhase::SizeProbe,
    )
    .expect("function::lower must succeed");
    let js = jsast::stmt_to_string(&lowered.decl);

    // Only `hot_cell` remains `= []` in the prelude; `dead_cell` is dropped, and both `cold_cell`
    // and `raw_store_cell` sink and fold directly into `[val]`.
    assert_eq!(
        js.matches("= []").count(),
        1,
        "only loop-carried hot_cell may remain `= []` in prelude:\n{js}"
    );
    assert_eq!(
        js.matches("= [$v1]").count(),
        2,
        "cold_cell and raw_store_cell must both sink and fold into `= [$v1]`:\n{js}"
    );
}

#[test]
fn sentinel_deferred_err_capture_and_passthrough_and_trivial_return_phi() {
    let mut interns = Interns::new();
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_f0 = interns.intern_str("_0");
    let s_callee = interns.intern_str("try_step");
    let s_sink = interns.intern_str("use_err");

    let t_u32 = TypeId(1);
    let t_str = TypeId(2);
    let t_ref_str = TypeId(3);
    let t_res = TypeId(4);
    let t_unit = TypeId(5);

    let mut u32_d = TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_u32),
    };
    u32_d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
        signed: false,
        width: mires_object::jir::types::IntWidth::W32,
    });
    interns.types.insert(u32_d);
    let mut str_d = TypeDescriptor {
        id: t_str,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unknown(false),
        js: base_facts(t_str),
    };
    str_d.js.is_indirect = true;
    interns.types.insert(str_d);
    let mut ref_str_d = TypeDescriptor {
        id: t_ref_str,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_str,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_ref_str),
    };
    ref_str_d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(ref_str_d);
    interns.types.insert(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: base_facts(t_unit),
    });

    let mut res_d = TypeDescriptor {
        id: t_res,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 10,
            },
            args: vec![t_u32, t_ref_str],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_ok,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_u32,
                            offset: 4,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_err,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_ref_str,
                            offset: 4,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::Direct(
                    mires_object::jir::types::IntWidth::W8,
                ),
                result_ok_variant: Some(mires_object::jir::types::VariantIdx(0)),
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_res),
    };
    res_d.js.is_indirect = true;
    res_d.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.types.insert(res_d);

    let shape = SentinelResultShape {
        ty: t_res,
        ok_variant: 0,
        ok_payload: SentinelOkPayload::Single {
            field: 0,
            ty: t_u32,
        },
        err_variant: 1,
        err_field: Some((0, t_ref_str)),
    };
    let callee_id = ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: 11,
        },
        instantiation: 0,
    };
    let sink_id = ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: 12,
        },
        instantiation: 0,
    };
    let sig = FlatSig {
        params: vec![None],
        result: Some(FlatResult::sentinel_result(t_res, shape)),
        spill: 1,
        returns_out_field: false,
    };
    let abi = AbiPlan::for_target_test(callee_id, JsName::new("try_step".to_owned()), sig.clone())
        .with_sentinel_err_test(JsName::new("$se".to_owned()));

    // 1. Non-passthrough match with used `Err` payload: deferred `$r1` capture inside `Err` arm,
    //    only a single `$se` check (no eager call-site `if (v === $se)` + second switch check).
    let mut mb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 13,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![t_u32],
            result: t_u32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let mx = mb.param(t_u32, OriginId(0));
    let mv = mb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: callee_id,
                link_name: s_callee,
            },
            args: vec![mx],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        t_res,
        OriginId(0),
    );
    let md = mb.op(
        FuncBuilder::ENTRY,
        OpKind::Discriminant(mv),
        t_u32,
        OriginId(0),
    );
    let b_ok = mb.block();
    let b_err = mb.block();
    mb.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: md,
            scrut_ty: t_u32,
            cases: vec![SwitchCase::bare(0, b_ok)],
            default: BlockTarget::bare(b_err),
        },
    );
    let mok = mb.op(
        b_ok,
        OpKind::Field {
            base: mv,
            variant: Some(0),
            field: 0,
        },
        t_u32,
        OriginId(0),
    );
    mb.terminate(b_ok, RTerm::Return(Some(mok)));
    let merr = mb.op(
        b_err,
        OpKind::Field {
            base: mv,
            variant: Some(1),
            field: 0,
        },
        t_ref_str,
        OriginId(0),
    );
    mb.effect(
        b_err,
        OpKind::Call {
            callee: RCallee::Direct {
                item: sink_id,
                link_name: s_sink,
            },
            args: vec![merr],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        OriginId(0),
    );
    let zero = mb.op(
        b_err,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        t_u32,
        OriginId(0),
    );
    mb.terminate(b_err, RTerm::Return(Some(zero)));
    let match_js = render_and_verify_func("match_err", &mb.finish(), &interns, Some(&abi), None);
    assert_eq!(
        match_js.matches("$se").count(),
        1,
        "deferred capture must test $se only once (not eagerly at call + again at switch):\n{match_js}"
    );
    assert!(
        match_js.contains("$r1 = void 0") || match_js.contains("$r1 = undefined"),
        "deferred Err arm must clear object-holding $r1:\n{match_js}"
    );

    // 2. Non-passthrough match with unused `Err` payload: still clears `$r1 = void 0;` on Err arm.
    let mut ub = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 14,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![t_u32],
            result: t_u32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let ux = ub.param(t_u32, OriginId(0));
    let uv = ub.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: callee_id,
                link_name: s_callee,
            },
            args: vec![ux],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        t_res,
        OriginId(0),
    );
    let ud = ub.op(
        FuncBuilder::ENTRY,
        OpKind::Discriminant(uv),
        t_u32,
        OriginId(0),
    );
    let ub_ok = ub.block();
    let ub_err = ub.block();
    ub.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: ud,
            scrut_ty: t_u32,
            cases: vec![SwitchCase::bare(0, ub_ok)],
            default: BlockTarget::bare(ub_err),
        },
    );
    let uok = ub.op(
        ub_ok,
        OpKind::Field {
            base: uv,
            variant: Some(0),
            field: 0,
        },
        t_u32,
        OriginId(0),
    );
    ub.terminate(ub_ok, RTerm::Return(Some(uok)));
    let uzero = ub.op(
        ub_err,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        t_u32,
        OriginId(0),
    );
    ub.terminate(ub_err, RTerm::Return(Some(uzero)));
    let unused_err_js =
        render_and_verify_func("match_unused_err", &ub.finish(), &interns, Some(&abi), None);
    assert_eq!(
        unused_err_js.matches("$se").count(),
        1,
        "unused-err deferred capture must test $se only once:\n{unused_err_js}"
    );
    assert!(
        unused_err_js.contains("$r1 = void 0") || unused_err_js.contains("$r1 = undefined"),
        "unused-err deferred arm must still clear $r1:\n{unused_err_js}"
    );
    assert!(
        !unused_err_js.contains("= $r1;"),
        "unused-err deferred arm must not bind an unused err temp:\n{unused_err_js}"
    );

    // 3. `?` pass-through + trivial `Return(phi)` elimination in outer SentinelResult function.
    let mut pb = FuncBuilder::new(
        callee_id,
        Signature {
            arguments: vec![t_u32],
            result: t_res,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let px = pb.param(t_u32, OriginId(0));
    let pv = pb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: callee_id,
                link_name: s_callee,
            },
            args: vec![px],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        t_res,
        OriginId(0),
    );
    let pd = pb.op(
        FuncBuilder::ENTRY,
        OpKind::Discriminant(pv),
        t_u32,
        OriginId(0),
    );
    let pb_ok = pb.block();
    let pb_err = pb.block();
    let pb_ret = pb.block();
    let ret_phi = pb.block_param(pb_ret, t_res, OriginId(0));
    pb.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: pd,
            scrut_ty: t_u32,
            cases: vec![SwitchCase::bare(0, pb_ok)],
            default: BlockTarget::bare(pb_err),
        },
    );
    let pok_f = pb.op(
        pb_ok,
        OpKind::Field {
            base: pv,
            variant: Some(0),
            field: 0,
        },
        t_u32,
        OriginId(0),
    );
    let pok = pb.op(
        pb_ok,
        OpKind::Aggregate {
            ty: t_res,
            variant: 0,
            active_field: None,
            fields: vec![pok_f],
        },
        t_res,
        OriginId(0),
    );
    pb.terminate(pb_ok, RTerm::Goto(BlockTarget::new(pb_ret, vec![pok])));
    let perr_f = pb.op(
        pb_err,
        OpKind::Field {
            base: pv,
            variant: Some(1),
            field: 0,
        },
        t_ref_str,
        OriginId(0),
    );
    let perr = pb.op(
        pb_err,
        OpKind::Aggregate {
            ty: t_res,
            variant: 1,
            active_field: None,
            fields: vec![perr_f],
        },
        t_res,
        OriginId(0),
    );
    pb.terminate(pb_err, RTerm::Goto(BlockTarget::new(pb_ret, vec![perr])));
    pb.terminate(pb_ret, RTerm::Return(Some(ret_phi)));
    let pass_js = render_and_verify_func(
        "passthrough_phi",
        &pb.finish(),
        &interns,
        Some(&abi),
        Some(&sig),
    );
    assert!(
        pass_js.contains("return $se;"),
        "`?` pass-through must emit direct `return $se;`:\n{pass_js}"
    );
    assert!(
        !pass_js.contains("$r1"),
        "pure `?` pass-through + trivial-return-phi must not read or rewrite $r1:\n{pass_js}"
    );
    assert!(
        !pass_js.contains(" ? "),
        "trivial-return-phi elimination must avoid merging through a return ternary:\n{pass_js}"
    );
}

#[test]
fn sentinel_multi_lane_tagged_ok_lowers_zero_alloc_shared_r1_and_escaping_and_discarded() {
    use crate::plan::abi_flat::{sentinel_result_shape, NichePayloadShape};

    let mut interns = Interns::new();
    let s_js = interns.intern_str("Js");
    let s_expref = interns.intern_str("Expref");
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_f0 = interns.intern_str("_0");
    let s_eval = interns.intern_str("eval_node");

    let t_u32 = TypeId(1);
    let t_str = TypeId(2);
    let t_ref_str = TypeId(3);
    let t_eval = TypeId(4);
    let t_res = TypeId(5);
    let t_unit = TypeId(6);

    let mut u32_d = TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_u32),
    };
    u32_d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
        signed: false,
        width: mires_object::jir::types::IntWidth::W32,
    });
    interns.types.insert(u32_d);
    let mut str_d = TypeDescriptor {
        id: t_str,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unknown(false),
        js: base_facts(t_str),
    };
    str_d.js.is_indirect = true;
    interns.types.insert(str_d);
    let ref_str_d = TypeDescriptor {
        id: t_ref_str,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_str,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_ref_str),
    };
    interns.types.insert(ref_str_d);
    interns.types.insert(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: base_facts(t_unit),
    });

    // `EvalVal = Js(&str) | Expref(&str)` (`IntTag`).
    let mut ev_d = TypeDescriptor {
        id: t_eval,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 20,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_js,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_ref_str,
                            offset: 4,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_expref,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_ref_str,
                            offset: 4,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::Direct(
                    mires_object::jir::types::IntWidth::W8,
                ),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_eval),
    };
    ev_d.js.is_indirect = true;
    ev_d.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.types.insert(ev_d);
    interns.types.set_specialized_enum_repr(
        t_eval,
        mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false },
    );

    // `Result<EvalVal, &str>` (`IntTag`).
    let mut res_d = TypeDescriptor {
        id: t_res,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 21,
            },
            args: vec![t_eval, t_ref_str],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_ok,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_eval,
                            offset: 4,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_err,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_ref_str,
                            offset: 4,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::Direct(
                    mires_object::jir::types::IntWidth::W8,
                ),
                result_ok_variant: Some(mires_object::jir::types::VariantIdx(0)),
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_res),
    };
    res_d.js.is_indirect = true;
    res_d.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.types.insert(res_d);
    interns.types.set_specialized_enum_repr(
        t_res,
        mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false },
    );

    let shape = sentinel_result_shape(&interns.types, t_res)
        .expect("Result<EvalVal, &str> must plan as SentinelResultShape");
    assert!(matches!(
        shape.ok_payload,
        SentinelOkPayload::Multi {
            field: 0,
            payload: NichePayloadShape::Tagged(_)
        }
    ));
    assert!(shape.shares_err_slot());
    let eval_id = ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: 22,
        },
        instantiation: 0,
    };
    let eval_sig = FlatSig {
        params: vec![None],
        result: Some(FlatResult::sentinel_result(t_res, shape)),
        spill: 1,
        returns_out_field: false,
    };
    let abi = AbiPlan::for_target_test(
        eval_id,
        JsName::new("eval_node".to_owned()),
        eval_sig.clone(),
    )
    .with_sentinel_err_test(JsName::new("$se".to_owned()));

    // 1. Recursive unboxed evaluator: calls `eval_node`, unwraps `Ok(EvalVal)`, switches on
    //    `EvalVal`'s tag, flips `Js(s)` -> `Ok(Expref(s))`, returns `Err(e)` on error.
    let mut eb = FuncBuilder::new(
        eval_id,
        Signature {
            arguments: vec![t_u32],
            result: t_res,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let ex = eb.param(t_u32, OriginId(0));
    let sub = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: eval_id,
                link_name: s_eval,
            },
            args: vec![ex],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        t_res,
        OriginId(0),
    );
    let sub_d = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Discriminant(sub),
        t_u32,
        OriginId(0),
    );
    let b_ok = eb.block();
    let b_err = eb.block();
    let b_js = eb.block();
    let b_exp = eb.block();
    eb.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: sub_d,
            scrut_ty: t_u32,
            cases: vec![SwitchCase::bare(0, b_ok)],
            default: BlockTarget::bare(b_err),
        },
    );
    let ev = eb.op(
        b_ok,
        OpKind::Field {
            base: sub,
            variant: Some(0),
            field: 0,
        },
        t_eval,
        OriginId(0),
    );
    let ev_d = eb.op(b_ok, OpKind::Discriminant(ev), t_u32, OriginId(0));
    eb.terminate(
        b_ok,
        RTerm::Switch {
            scrut: ev_d,
            scrut_ty: t_u32,
            cases: vec![SwitchCase::bare(0, b_js)],
            default: BlockTarget::bare(b_exp),
        },
    );
    let js_s = eb.op(
        b_js,
        OpKind::Field {
            base: ev,
            variant: Some(0),
            field: 0,
        },
        t_ref_str,
        OriginId(0),
    );
    let flipped = eb.op(
        b_js,
        OpKind::Aggregate {
            ty: t_eval,
            variant: 1,
            active_field: None,
            fields: vec![js_s],
        },
        t_eval,
        OriginId(0),
    );
    let ok_flipped = eb.op(
        b_js,
        OpKind::Aggregate {
            ty: t_res,
            variant: 0,
            active_field: None,
            fields: vec![flipped],
        },
        t_res,
        OriginId(0),
    );
    eb.terminate(b_js, RTerm::Return(Some(ok_flipped)));
    eb.terminate(b_exp, RTerm::Return(Some(sub)));
    let err_s = eb.op(
        b_err,
        OpKind::Field {
            base: sub,
            variant: Some(1),
            field: 0,
        },
        t_ref_str,
        OriginId(0),
    );
    let ret_err = eb.op(
        b_err,
        OpKind::Aggregate {
            ty: t_res,
            variant: 1,
            active_field: None,
            fields: vec![err_s],
        },
        t_res,
        OriginId(0),
    );
    eb.terminate(b_err, RTerm::Return(Some(ret_err)));
    let unboxed_js = render_and_verify_func(
        "eval_node",
        &eb.finish(),
        &interns,
        Some(&abi),
        Some(&eval_sig),
    );
    assert!(
        !unboxed_js.contains("TAG"),
        "multi-lane SentinelOkPayload::Multi unboxed evaluator must emit ZERO TAG allocations:\n{unboxed_js}"
    );
    assert!(
        unboxed_js.contains("$r1 = void 0") || unboxed_js.contains("$r1 = undefined"),
        "shared 2-lane capture must clear object-holding $r1:\n{unboxed_js}"
    );
    assert!(
        unboxed_js.contains("$r1 =") && unboxed_js.contains("$se"),
        "must return multi-lane Ok via $r1 and Err via $se:\n{unboxed_js}"
    );

    // 2. Escaping caller materializes canonical `Result<EvalVal, &str>`.
    let mut esc_b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 23,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![t_u32],
            result: t_res,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let esc_x = esc_b.param(t_u32, OriginId(0));
    let esc_r = esc_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: eval_id,
                link_name: s_eval,
            },
            args: vec![esc_x],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        t_res,
        OriginId(0),
    );
    esc_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(esc_r)));
    let esc_js = render_and_verify_func("esc_eval", &esc_b.finish(), &interns, Some(&abi), None);
    assert!(
        esc_js.contains("=== $se") && esc_js.contains("TAG: 0") && esc_js.contains("TAG: 1"),
        "escaping multi-lane caller must materialize canonical Ok(EvalVal) and Err:\n{esc_js}"
    );
    assert!(
        esc_js.contains("$r1 = void 0") || esc_js.contains("$r1 = undefined"),
        "escaping multi-lane caller must clear object-holding $r1:\n{esc_js}"
    );

    // 3. Discarded call (`op.result == None`) must clear `$r1 = void 0;`.
    let mut disc_b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 24,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![t_u32],
            result: t_unit,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let dx = disc_b.param(t_u32, OriginId(0));
    disc_b.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: eval_id,
                link_name: s_eval,
            },
            args: vec![dx],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        OriginId(0),
    );
    let du = disc_b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Unit),
        t_unit,
        OriginId(0),
    );
    disc_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(du)));
    let disc_js =
        render_and_verify_func("discard_eval", &disc_b.finish(), &interns, Some(&abi), None);
    assert!(
        disc_js.contains("$r1 = void 0") || disc_js.contains("$r1 = undefined"),
        "discarded multi-lane sentinel call must clear object-holding $r1:\n{disc_js}"
    );
}
