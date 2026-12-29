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
        is_freeze: false,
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
            is_freeze: false,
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
            is_freeze: false,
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
        js_mut_v0.contains("TAG: 0") && js_mut_v0.contains("_0:") && js_mut_v0.contains("_1: 0"),
        "1-field variant must be padded to uniform hidden class:\n{js_mut_v0}"
    );
    assert!(
        js_mut_v2.contains("TAG: 2") && js_mut_v2.contains("_0: 0") && js_mut_v2.contains("_1: 0"),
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
        init_js.contains("TAG: 2") && init_js.contains("_0: 0") && init_js.contains("_1: 0"),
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
            is_freeze: false,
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
            is_freeze: false,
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
            is_freeze: false,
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
            && js_const.contains("{ TAG: 1, _0: 0, _1: 0 }"),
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
        is_freeze: false,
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
        is_freeze: false,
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

#[test]
fn typeof_union_end_to_end_js_codegen_and_node_execution() {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::{
        BasicBlock, BinaryOp, Body, BodySemantic, BorrowKind, FnBody, Local, LocalId, LocalRole,
        Operand, OperandKind, Place, Projection, Rvalue, Statement, StatementKind, Terminator,
    };
    use mires_object::jir::types::{
        AdtKind, EnumMeta, EnumTagLayout, FieldIdx, FloatWidth, IntWidth, JsShape, NominalAbi,
        SpecializedEnumRepr, StructMeta, TypeofTag, TypeofUnionRepr, TypeofVariant, VariantIdx,
        WireEnumRepr,
    };

    let mut interns = Interns::new();
    let s_null = interns.intern_str("Null");
    let s_text = interns.intern_str("Text");
    let s_num = interns.intern_str("Number");
    let s_flag = interns.intern_str("Bool");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_s = interns.intern_str("s");
    let s_bump = interns.intern_str("bump_scrut");
    let s_drop_cb = interns.intern_str("record_drop");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_f64 = TypeId(3);
    let t_bool = TypeId(4);
    let t_box_text = TypeId(5);
    let t_val = TypeId(6);
    let t_opt_val = TypeId(7);
    let t_mut_ref_val = TypeId(8);
    let t_mut_ref_f64 = TypeId(9);

    interns.intern_type(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: base_facts(t_unit),
    });
    let mut u32_js = base_facts(t_u32);
    u32_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.intern_type(TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: u32_js,
    });
    interns.intern_type(TypeDescriptor {
        id: t_f64,
        name: None,
        kind: TypeKind::Float(FloatWidth::F64),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: base_facts(t_f64),
    });
    interns.intern_type(TypeDescriptor {
        id: t_bool,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: base_facts(t_bool),
    });
    // Mutable Copy-like indirect struct `{ s: u32 }` so `Value` has `needs_clone = true`!
    let mut box_text_js = base_facts(t_box_text);
    box_text_js.is_indirect = true;
    box_text_js.needs_clone = true;
    interns.intern_type(TypeDescriptor {
        id: t_box_text,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_text,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_s),
                    ty: t_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: box_text_js,
    });

    // Value { Null, Text(BoxText), Number(f64), Bool(bool) } -> TypeofUnion with needs_clone = true.
    let mut val_js = base_facts(t_val);
    val_js.is_indirect = false;
    val_js.needs_clone = true;
    val_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(TypeDescriptor {
        id: t_val,
        name: None,
        kind: TypeKind::Adt {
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
                        name: s_null,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_text,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_box_text,
                            offset: 8,
                        }]),
                        logical_discr: 1,
                    },
                    VariantDescriptor {
                        name: s_num,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_f64,
                            offset: 8,
                        }]),
                        logical_discr: 2,
                    },
                    VariantDescriptor {
                        name: s_flag,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_bool,
                            offset: 8,
                        }]),
                        logical_discr: 3,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
        js: val_js,
    });
    let tu_repr = TypeofUnionRepr::try_new(&[
        TypeofVariant::null(),
        TypeofVariant::payload(TypeofTag::Object, FieldIdx(0)).unwrap(),
        TypeofVariant::payload(TypeofTag::Number, FieldIdx(0)).unwrap(),
        TypeofVariant::payload(TypeofTag::Boolean, FieldIdx(0)).unwrap(),
    ])
    .unwrap();
    interns
        .types
        .set_specialized_enum_repr(t_val, SpecializedEnumRepr::TypeofUnion(tu_repr));

    // Option<Value> -> SentinelNiche (`$sn`).
    let mut opt_js = base_facts(t_opt_val);
    opt_js.is_indirect = false;
    opt_js.needs_clone = true;
    opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(TypeDescriptor {
        id: t_opt_val,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 3,
            },
            args: vec![t_val],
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
                            ty: t_val,
                            offset: 8,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
        js: opt_js,
    });
    interns.types.set_sentinel_none(Some("$sn".to_owned()));
    interns.types.set_specialized_enum_repr(
        t_opt_val,
        SpecializedEnumRepr::SentinelNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
            some_field: FieldIdx(0),
        },
    );
    let mut mr_val_js = base_facts(t_mut_ref_val);
    mr_val_js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.intern_type(TypeDescriptor {
        id: t_mut_ref_val,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_val,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: mr_val_js,
    });
    let mut mr_f64_js = base_facts(t_mut_ref_f64);
    mr_f64_js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.intern_type(TypeDescriptor {
        id: t_mut_ref_f64,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_f64,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: mr_f64_js,
    });

    let item_id = |hash: u64| ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: hash,
        },
        instantiation: 0,
    };
    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: args.len() as u16,
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };

    // 1. `mk_val(kind: u32, n: f64, b: bool, s: u32) -> Value`
    let mut b_mk = FuncBuilder::new(
        item_id(10),
        mk_sig(vec![t_u32, t_f64, t_bool, t_u32], t_val),
    );
    let k = b_mk.param(t_u32, OriginId(0));
    let n = b_mk.param(t_f64, OriginId(0));
    let fl = b_mk.param(t_bool, OriginId(0));
    let sv = b_mk.param(t_u32, OriginId(0));
    let bb_null = b_mk.block();
    let bb_text = b_mk.block();
    let bb_num = b_mk.block();
    let bb_bool = b_mk.block();
    b_mk.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: k,
            scrut_ty: t_u32,
            cases: vec![
                SwitchCase {
                    value: 0,
                    target: BlockTarget::bare(bb_null),
                },
                SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(bb_text),
                },
                SwitchCase {
                    value: 2,
                    target: BlockTarget::bare(bb_num),
                },
            ],
            default: BlockTarget::bare(bb_bool),
        },
    );
    let v_null = b_mk.op(
        bb_null,
        OpKind::Aggregate {
            ty: t_val,
            variant: 0,
            active_field: None,
            fields: Vec::new(),
        },
        t_val,
        OriginId(0),
    );
    b_mk.terminate(bb_null, RTerm::Return(Some(v_null)));
    let obj_s = b_mk.op(
        bb_text,
        OpKind::Aggregate {
            ty: t_box_text,
            variant: 0,
            active_field: None,
            fields: vec![sv],
        },
        t_box_text,
        OriginId(0),
    );
    let v_text = b_mk.op(
        bb_text,
        OpKind::Aggregate {
            ty: t_val,
            variant: 1,
            active_field: None,
            fields: vec![obj_s],
        },
        t_val,
        OriginId(0),
    );
    b_mk.terminate(bb_text, RTerm::Return(Some(v_text)));
    let v_num = b_mk.op(
        bb_num,
        OpKind::Aggregate {
            ty: t_val,
            variant: 2,
            active_field: None,
            fields: vec![n],
        },
        t_val,
        OriginId(0),
    );
    b_mk.terminate(bb_num, RTerm::Return(Some(v_num)));
    let v_bool = b_mk.op(
        bb_bool,
        OpKind::Aggregate {
            ty: t_val,
            variant: 3,
            active_field: None,
            fields: vec![fl],
        },
        t_val,
        OriginId(0),
    );
    b_mk.terminate(bb_bool, RTerm::Return(Some(v_bool)));
    let js_mk = render_and_verify_func("mk_val", &b_mk.finish(), &interns, None, None);

    // 2. `val_discr(v: Value) -> u32`
    let mut b_discr = FuncBuilder::new(item_id(11), mk_sig(vec![t_val], t_u32));
    let pv = b_discr.param(t_val, OriginId(0));
    let dv = b_discr.op(
        FuncBuilder::ENTRY,
        OpKind::Discriminant(pv),
        t_u32,
        OriginId(0),
    );
    b_discr.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(dv)));
    let js_discr = render_and_verify_func("val_discr", &b_discr.finish(), &interns, None, None);

    // 3. `eval_switch(v: Value) -> f64` (4-arm switch + payload extraction)
    let mut b_sw = FuncBuilder::new(item_id(12), mk_sig(vec![t_val], t_f64));
    let sv0 = b_sw.param(t_val, OriginId(0));
    let sd0 = b_sw.op(
        FuncBuilder::ENTRY,
        OpKind::Discriminant(sv0),
        t_u32,
        OriginId(0),
    );
    let sw_null = b_sw.block();
    let sw_text = b_sw.block();
    let sw_num = b_sw.block();
    let sw_bool = b_sw.block();
    b_sw.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: sd0,
            scrut_ty: t_u32,
            cases: vec![
                SwitchCase {
                    value: 0,
                    target: BlockTarget::bare(sw_null),
                },
                SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(sw_text),
                },
                SwitchCase {
                    value: 2,
                    target: BlockTarget::bare(sw_num),
                },
            ],
            default: BlockTarget::bare(sw_bool),
        },
    );
    let c_neg1 = b_sw.op(
        sw_null,
        OpKind::Const(ConstTree::Scalar {
            bits: u128::from((-1.0f64).to_bits()),
            width: IntWidth::W64,
        }),
        t_f64,
        OriginId(0),
    );
    b_sw.terminate(sw_null, RTerm::Return(Some(c_neg1)));
    let f_txt = b_sw.op(
        sw_text,
        OpKind::Field {
            base: sv0,
            variant: Some(1),
            field: 0,
        },
        t_box_text,
        OriginId(0),
    );
    let f_txt_s = b_sw.op(
        sw_text,
        OpKind::Field {
            base: f_txt,
            variant: None,
            field: 0,
        },
        t_u32,
        OriginId(0),
    );
    let f_txt_f = b_sw.op(
        sw_text,
        OpKind::Cast {
            kind: mires_object::jir::semantic::CastKind::IntToFloat,
            v: f_txt_s,
            from: t_u32,
            to: t_f64,
        },
        t_f64,
        OriginId(0),
    );
    b_sw.terminate(sw_text, RTerm::Return(Some(f_txt_f)));
    let f_num = b_sw.op(
        sw_num,
        OpKind::Field {
            base: sv0,
            variant: Some(2),
            field: 0,
        },
        t_f64,
        OriginId(0),
    );
    b_sw.terminate(sw_num, RTerm::Return(Some(f_num)));
    let f_bool = b_sw.op(
        sw_bool,
        OpKind::Field {
            base: sv0,
            variant: Some(3),
            field: 0,
        },
        t_bool,
        OriginId(0),
    );
    let bb_bt = b_sw.block();
    let bb_bf = b_sw.block();
    b_sw.terminate(
        sw_bool,
        RTerm::Switch {
            scrut: f_bool,
            scrut_ty: t_bool,
            cases: vec![SwitchCase {
                value: 1,
                target: BlockTarget::bare(bb_bt),
            }],
            default: BlockTarget::bare(bb_bf),
        },
    );
    let c_100 = b_sw.op(
        bb_bt,
        OpKind::Const(ConstTree::Scalar {
            bits: u128::from(100.0f64.to_bits()),
            width: IntWidth::W64,
        }),
        t_f64,
        OriginId(0),
    );
    b_sw.terminate(bb_bt, RTerm::Return(Some(c_100)));
    let c_200 = b_sw.op(
        bb_bf,
        OpKind::Const(ConstTree::Scalar {
            bits: u128::from(200.0f64.to_bits()),
            width: IntWidth::W64,
        }),
        t_f64,
        OriginId(0),
    );
    b_sw.terminate(bb_bf, RTerm::Return(Some(c_200)));
    let js_sw = render_and_verify_func("eval_switch", &b_sw.finish(), &interns, None, None);

    // 4. `switch_side_effect_once() -> u32`: scrutinee is a direct call, proves single eval!
    let mut b_se = FuncBuilder::new(item_id(13), mk_sig(Vec::new(), t_u32));
    let call_v = b_se.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item_id(90),
                link_name: s_bump,
            },
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        t_val,
        OriginId(0),
    );
    let call_d = b_se.op(
        FuncBuilder::ENTRY,
        OpKind::Discriminant(call_v),
        t_u32,
        OriginId(0),
    );
    let se_nb = b_se.block();
    let se_other = b_se.block();
    b_se.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: call_d,
            scrut_ty: t_u32,
            cases: vec![
                SwitchCase {
                    value: 0,
                    target: BlockTarget::bare(se_nb),
                },
                SwitchCase {
                    value: 3,
                    target: BlockTarget::bare(se_nb),
                },
            ],
            default: BlockTarget::bare(se_other),
        },
    );
    let r_11 = b_se.op(
        se_nb,
        OpKind::Const(ConstTree::Scalar {
            bits: 11,
            width: IntWidth::W32,
        }),
        t_u32,
        OriginId(0),
    );
    b_se.terminate(se_nb, RTerm::Return(Some(r_11)));
    let r_22 = b_se.op(
        se_other,
        OpKind::Const(ConstTree::Scalar {
            bits: 22,
            width: IntWidth::W32,
        }),
        t_u32,
        OriginId(0),
    );
    b_se.terminate(se_other, RTerm::Return(Some(r_22)));
    let js_se = render_and_verify_func(
        "switch_side_effect_once",
        &b_se.finish(),
        &interns,
        None,
        None,
    );

    // 5. `clone_val(v: Value) -> Value` (`OpKind::Copy` must shallow-clone Object variant only)
    let mut b_cl = FuncBuilder::new(item_id(14), mk_sig(vec![t_val], t_val));
    let cv = b_cl.param(t_val, OriginId(0));
    let copied = b_cl.op(FuncBuilder::ENTRY, OpKind::Copy(cv), t_val, OriginId(0));
    b_cl.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(copied)));
    let js_cl = render_and_verify_func("clone_val", &b_cl.finish(), &interns, None, None);

    // 6. `opt_classify(o: Option<Value>) -> u32`:
    //    None => 99, Some(Null) => 10, Some(Text) => 11, Some(Number) => 12, Some(Bool) => 13
    let mut b_opt = FuncBuilder::new(item_id(15), mk_sig(vec![t_opt_val], t_u32));
    let po = b_opt.param(t_opt_val, OriginId(0));
    let od = b_opt.op(
        FuncBuilder::ENTRY,
        OpKind::Discriminant(po),
        t_u32,
        OriginId(0),
    );
    let bb_onone = b_opt.block();
    let bb_osome = b_opt.block();
    b_opt.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: od,
            scrut_ty: t_u32,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget::bare(bb_onone),
            }],
            default: BlockTarget::bare(bb_osome),
        },
    );
    let c99 = b_opt.op(
        bb_onone,
        OpKind::Const(ConstTree::Scalar {
            bits: 99,
            width: IntWidth::W32,
        }),
        t_u32,
        OriginId(0),
    );
    b_opt.terminate(bb_onone, RTerm::Return(Some(c99)));
    let inner = b_opt.op(
        bb_osome,
        OpKind::Field {
            base: po,
            variant: Some(1),
            field: 0,
        },
        t_val,
        OriginId(0),
    );
    let id_inner = b_opt.op(bb_osome, OpKind::Discriminant(inner), t_u32, OriginId(0));
    let c10 = b_opt.op(
        bb_osome,
        OpKind::Const(ConstTree::Scalar {
            bits: 10,
            width: IntWidth::W32,
        }),
        t_u32,
        OriginId(0),
    );
    let out_o = b_opt.op(
        bb_osome,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: id_inner,
            r: c10,
            ty: t_u32,
        },
        t_u32,
        OriginId(0),
    );
    b_opt.terminate(bb_osome, RTerm::Return(Some(out_o)));
    let js_opt = render_and_verify_func("opt_classify", &b_opt.finish(), &interns, None, None);

    // 7. `mk_opt_none() -> Option<Value>` & `mk_opt_some(v: Value) -> Option<Value>`
    let mut b_on = FuncBuilder::new(item_id(16), mk_sig(Vec::new(), t_opt_val));
    let v_on = b_on.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Variant {
            variant: VariantIdx(0),
            fields: Vec::new(),
        }),
        t_opt_val,
        OriginId(0),
    );
    b_on.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v_on)));
    let js_on = render_and_verify_func("mk_opt_none", &b_on.finish(), &interns, None, None);

    let mut b_os = FuncBuilder::new(item_id(17), mk_sig(vec![t_val], t_opt_val));
    let vos_in = b_os.param(t_val, OriginId(0));
    let v_os = b_os.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: t_opt_val,
            variant: 1,
            active_field: None,
            fields: vec![vos_in],
        },
        t_opt_val,
        OriginId(0),
    );
    b_os.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v_os)));
    let js_os = render_and_verify_func("mk_opt_some", &b_os.finish(), &interns, None, None);

    // 8. `drop_val(v: Value)` switches on Discriminant and calls `record_drop(v.s)` ONLY on Text
    let mut b_dr = FuncBuilder::new(item_id(18), mk_sig(vec![t_val], t_unit));
    let dr_in = b_dr.param(t_val, OriginId(0));
    let dr_d = b_dr.op(
        FuncBuilder::ENTRY,
        OpKind::Discriminant(dr_in),
        t_u32,
        OriginId(0),
    );
    let dr_text = b_dr.block();
    let dr_done = b_dr.block();
    b_dr.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: dr_d,
            scrut_ty: t_u32,
            cases: vec![SwitchCase {
                value: 1,
                target: BlockTarget::bare(dr_text),
            }],
            default: BlockTarget::bare(dr_done),
        },
    );
    let dr_box = b_dr.op(
        dr_text,
        OpKind::Field {
            base: dr_in,
            variant: Some(1),
            field: 0,
        },
        t_box_text,
        OriginId(0),
    );
    let dr_s = b_dr.op(
        dr_text,
        OpKind::Field {
            base: dr_box,
            variant: None,
            field: 0,
        },
        t_u32,
        OriginId(0),
    );
    b_dr.effect(
        dr_text,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item_id(91),
                link_name: s_drop_cb,
            },
            args: vec![dr_s],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        OriginId(0),
    );
    b_dr.terminate(dr_text, RTerm::Goto(BlockTarget::bare(dr_done)));
    let dr_u = b_dr.op(dr_done, OpKind::Const(ConstTree::Unit), t_unit, OriginId(0));
    b_dr.terminate(dr_done, RTerm::Return(Some(dr_u)));
    let js_dr = render_and_verify_func("drop_val", &b_dr.finish(), &interns, None, None);

    // 9. MIR -> SSA -> JS test for `SetField([Downcast(1), Field(0)])` + `SetDiscriminant(1)`
    //    AND `&mut payload` mutation (`BorrowView([Downcast(2), Field(0)])` -> `*n = *n + 1.5`).
    let mir_assemble = FnBody {
        item: item_id(19),
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: t_val,
            },
            Local {
                role: LocalRole::Argument,
                ty: t_box_text,
            },
        ]),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![
                Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: vec![
                                Projection::Downcast {
                                    variant: VariantIdx(1),
                                },
                                Projection::Field {
                                    field: FieldIdx(0),
                                    ty: t_box_text,
                                },
                            ],
                            ty: t_box_text,
                        },
                        value: Rvalue::Use(Operand {
                            ty: t_box_text,
                            kind: OperandKind::Move(Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: t_box_text,
                            }),
                        }),
                    },
                },
                Statement {
                    kind: StatementKind::SetDiscriminant {
                        place: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: t_val,
                        },
                        variant: VariantIdx(1),
                    },
                },
            ],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: mk_sig(vec![t_box_text], t_val),
    };
    let lower_full_mir = |name: &str, body: &Body| -> String {
        let ssa = crate::lower::ssa::build(body, None, &interns.types, &interns)
            .expect("MIR->SSA for TypeofUnion must succeed");
        let js_name = JsName::from(name);
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(ssa.item));
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let plans = crate::lower::WholeProgramPlans::default();
        let input = crate::lower::LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(body),
            origins: None,
            origin_object: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            plans: &plans,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::default(),
            ascii: None,
        };
        let lowered = crate::lower::lower_func_probe(&input, &ssa)
            .expect("full function lowering for TypeofUnion must succeed");
        let cfg = crate::lower::js::verify_ast::VerifyConfig::default();
        if let Err(errs) = crate::lower::js::verify_ast::verify_decl(&lowered.decl, &cfg) {
            panic!(
                "verify_ast failed for `{name}`:\n{}\nJS:\n{}",
                crate::lower::js::verify_ast::format_errors(&errs),
                jsast::stmt_to_string(&lowered.decl),
            );
        }
        jsast::stmt_to_string(&lowered.decl)
    };

    let js_assemble = lower_full_mir("mir_assemble_text", &Body::Function(mir_assemble));

    let mir_mut_num = FnBody {
        item: item_id(20),
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: t_val,
            },
            Local {
                role: LocalRole::Argument,
                ty: t_val,
            },
            Local {
                role: LocalRole::Temporary,
                ty: t_mut_ref_f64,
            },
            Local {
                role: LocalRole::Temporary,
                ty: t_f64,
            },
        ]),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![
                Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(2),
                            projection: Vec::new(),
                            ty: t_mut_ref_f64,
                        },
                        value: Rvalue::Reference {
                            kind: BorrowKind::Mutable,
                            place: Place {
                                local: LocalId(1),
                                projection: vec![
                                    Projection::Downcast {
                                        variant: VariantIdx(2),
                                    },
                                    Projection::Field {
                                        field: FieldIdx(0),
                                        ty: t_f64,
                                    },
                                ],
                                ty: t_f64,
                            },
                        },
                    },
                },
                Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(3),
                            projection: Vec::new(),
                            ty: t_f64,
                        },
                        value: Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: Operand {
                                ty: t_f64,
                                kind: OperandKind::Copy(Place {
                                    local: LocalId(2),
                                    projection: vec![Projection::Deref],
                                    ty: t_f64,
                                }),
                            },
                            right: Operand {
                                ty: t_f64,
                                kind: OperandKind::Constant(
                                    mires_object::jir::semantic::Constant::Memory(
                                        ConstTree::Scalar {
                                            bits: u128::from(1.5f64.to_bits()),
                                            width: IntWidth::W64,
                                        },
                                    ),
                                ),
                            },
                        },
                    },
                },
                Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(2),
                            projection: vec![Projection::Deref],
                            ty: t_f64,
                        },
                        value: Rvalue::Use(Operand {
                            ty: t_f64,
                            kind: OperandKind::Move(Place {
                                local: LocalId(3),
                                projection: Vec::new(),
                                ty: t_f64,
                            }),
                        }),
                    },
                },
                Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: t_val,
                        },
                        value: Rvalue::Use(Operand {
                            ty: t_val,
                            kind: OperandKind::Move(Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: t_val,
                            }),
                        }),
                    },
                },
            ],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: mk_sig(vec![t_val], t_val),
    };
    let js_mut_num = lower_full_mir("mir_mut_num", &Body::Function(mir_mut_num));

    // Codegen invariants: zero TAG wrapper objects, uses `=== null` and `typeof`!
    for (label, js) in [
        ("mk_val", &js_mk),
        ("val_discr", &js_discr),
        ("eval_switch", &js_sw),
        ("clone_val", &js_cl),
        ("opt_classify", &js_opt),
        ("drop_val", &js_dr),
        ("mir_assemble_text", &js_assemble),
    ] {
        assert!(
            !js.contains("TAG"),
            "{label} must not emit any TAG wrapper:\n{js}"
        );
    }
    assert!(
        js_discr.contains("=== null") && js_discr.contains("typeof"),
        "val_discr must emit `=== null` and `typeof`:\n{js_discr}"
    );
    assert!(
        js_cl.contains("typeof") && js_cl.contains("!== null"),
        "clone_val must guard Object payload cloning with typeof/null check:\n{js_cl}"
    );
    assert!(
        js_opt.contains("$sn"),
        "opt_classify must test SentinelNiche $sn:\n{js_opt}"
    );

    // Execute all lowered functions in Node.js to prove exact runtime semantics.
    let script = format!(
        r#"
const assert = require("node:assert/strict");
const $sn = {{}};
let scrutCalls = 0;
let nextScrutVal = null;
function bump_scrut() {{ scrutCalls++; return nextScrutVal; }}
const dropped = [];
function record_drop(s) {{ dropped.push(s); }}

{js_mk}
{js_discr}
{js_sw}
{js_se}
{js_cl}
{js_opt}
{js_on}
{js_os}
{js_dr}
{js_assemble}
{js_mut_num}

const vNull = mk_val(0, 0, false, 0);
const vText = mk_val(1, 0, false, 77);
const vNum = mk_val(2, 42.5, false, 0);
const vZero = mk_val(2, 0.0, false, 0);
const vNegZero = mk_val(2, -0.0, false, 0);
const vNaN = mk_val(2, NaN, false, 0);
const vTrue = mk_val(3, 0, true, 0);
const vFalse = mk_val(3, 0, false, 0);

// 1. Direct unboxed JS representations
assert.strictEqual(vNull, null);
assert.deepStrictEqual(vText, {{ s: 77 }});
assert.strictEqual(vNum, 42.5);
assert.strictEqual(vFalse, false);
assert.strictEqual(vTrue, true);

// 2. Discriminant for every variant including edge-case numbers/booleans
assert.strictEqual(val_discr(vNull), 0);
assert.strictEqual(val_discr(vText), 1);
assert.strictEqual(val_discr(vNum), 2);
assert.strictEqual(val_discr(vZero), 2);
assert.strictEqual(val_discr(vNegZero), 2);
assert.strictEqual(val_discr(vNaN), 2);
assert.strictEqual(val_discr(vTrue), 3);
assert.strictEqual(val_discr(vFalse), 3);

// 3. Switch + payload extraction
assert.strictEqual(eval_switch(vNull), -1);
assert.strictEqual(eval_switch(vText), 77);
assert.strictEqual(eval_switch(vNum), 42.5);
assert.strictEqual(eval_switch(vTrue), 100);
assert.strictEqual(eval_switch(vFalse), 200);

// 4. Side-effecting scrutinee evaluated strictly ONCE across multi-tag subset switch
for (const [v, exp] of [[vNull, 11], [vTrue, 11], [vFalse, 11], [vNum, 22], [vText, 22]]) {{
  scrutCalls = 0;
  nextScrutVal = v;
  assert.strictEqual(switch_side_effect_once(), exp);
  assert.strictEqual(scrutCalls, 1);
}}

// 5. Clone: shallow-copies Object variant without aliasing, leaves primitives intact
const clonedText = clone_val(vText);
assert.deepStrictEqual(clonedText, {{ s: 77 }});
assert.notStrictEqual(clonedText, vText);
clonedText.s = 999;
assert.strictEqual(vText.s, 77);
assert.strictEqual(clone_val(vNull), null);
assert.strictEqual(clone_val(vNum), 42.5);
assert.strictEqual(clone_val(vFalse), false);

// 6. Option<Value> SentinelNiche: ZERO null collision!
assert.strictEqual(opt_classify(mk_opt_none()), 99);
assert.strictEqual(opt_classify(mk_opt_some(vNull)), 10);
assert.strictEqual(opt_classify(mk_opt_some(vText)), 11);
assert.strictEqual(opt_classify(mk_opt_some(vZero)), 12);
assert.strictEqual(opt_classify(mk_opt_some(vFalse)), 13);

// 7. Drop dispatch: fires ONLY for Text(Object), no-op for Null/Number/Bool
drop_val(vNull);
drop_val(vNum);
drop_val(vFalse);
drop_val(vText);
assert.deepStrictEqual(dropped, [77]);

// 8. MIR SetField+SetDiscriminant assembly & &mut payload mutation
const assembled = mir_assemble_text({{ s: 123 }});
assert.deepStrictEqual(assembled, {{ s: 123 }});
assert.strictEqual(val_discr(assembled), 1);
assert.strictEqual(mir_mut_num(10.0), 11.5);
"#
    );

    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node executable must run");
    assert!(
        out.status.success(),
        "Node.js TypeofUnion execution test failed:\nstdout:\n{}\nstderr:\n{}\nscript:\n{script}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end ZeroNicheU32 + TaggedInt (Wide32, Small, nested NullNiche, MIR assembly, shared borrow) lowering and Node.js execution test"
)]
fn zero_niche_u32_and_tagged_int_end_to_end_node_execution() {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, Body, BodySemantic, BorrowKind, FnBody, Local, LocalId,
        LocalRole, Operand, OperandKind, Place, Projection, Rvalue, Signature, Statement,
        StatementKind, Terminator,
    };
    use mires_object::jir::types::{
        AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx, FieldKey, IntFacts, IntWidth,
        JsShape, LayoutFacts, Niche, NominalAbi, PinnedBoundary, PointerForm, SpecializedEnumRepr,
        StructMeta, TaggedIntPayloadKind, TaggedIntRepr, TaggedIntVariant, TransparentField,
        VariantDescriptor, VariantIdx, WireEnumRepr,
    };

    let mut interns = Interns::new();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_signal = interns.intern_str("Signal");
    let s_computed = interns.intern_str("Computed");
    let s_node_id = interns.intern_str("NodeId");
    let s_nz = interns.intern_str("NonZeroU32");
    let s_f0 = interns.intern_str("_0");
    let s_empty = interns.intern_str("Empty");
    let s_flag = interns.intern_str("Flag");
    let s_b8 = interns.intern_str("B8");
    let s_s8 = interns.intern_str("S8");
    let s_b16 = interns.intern_str("B16");
    let s_s16 = interns.intern_str("S16");
    let s_ch = interns.intern_str("Ch");
    let s_u = interns.intern_str("U");
    let s_i = interns.intern_str("I");
    let s_ua = interns.intern_str("UnitA");
    let s_ub = interns.intern_str("UnitB");
    let s_tiny = interns.intern_str("Tiny");
    let s_code = interns.intern_str("Code");

    let t_u32 = TypeId(1);
    let t_i32 = TypeId(2);
    let t_u8 = TypeId(3);
    let t_i8 = TypeId(4);
    let t_u16 = TypeId(5);
    let t_i16 = TypeId(6);
    let t_bool = TypeId(7);
    let t_char = TypeId(8);
    let t_nz = TypeId(9);
    let t_node_id = TypeId(10);
    let t_opt_node = TypeId(11);
    let t_opt_opt_node = TypeId(12);
    let t_source = TypeId(13);
    let t_opt_source = TypeId(14);
    let t_ref_node_id = TypeId(15);
    let t_wide9 = TypeId(16);
    let t_small4 = TypeId(17);

    let add_int = |interns: &mut Interns, id: TypeId, signed: bool, width: IntWidth, sz: u64| {
        let mut js = base_facts(id);
        js.shape = JsShape::Int(IntFacts { signed, width });
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer { signed, width },
            layout: LayoutFacts::sized(sz, std::num::NonZeroU64::new(sz).unwrap()),
            js,
        });
    };
    add_int(&mut interns, t_u32, false, IntWidth::W32, 4);
    add_int(&mut interns, t_i32, true, IntWidth::W32, 4);
    add_int(&mut interns, t_u8, false, IntWidth::W8, 1);
    add_int(&mut interns, t_i8, true, IntWidth::W8, 1);
    add_int(&mut interns, t_u16, false, IntWidth::W16, 2);
    add_int(&mut interns, t_i16, true, IntWidth::W16, 2);
    interns.intern_type(TypeDescriptor {
        id: t_bool,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: base_facts(t_bool),
    });
    interns.intern_type(TypeDescriptor {
        id: t_char,
        name: None,
        kind: TypeKind::Char,
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_char),
    });

    // Transparent NonZeroU32 -> u32 and NodeId -> NonZeroU32.
    let mut nz_js = base_facts(t_nz);
    nz_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_u32,
    });
    nz_js.peeled = t_u32;
    interns.intern_type(TypeDescriptor {
        id: t_nz,
        name: Some(s_nz),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nz,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: t_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: nz_js,
    });
    let mut nid_js = base_facts(t_node_id);
    nid_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_nz,
    });
    nid_js.peeled = t_u32;
    interns.intern_type(TypeDescriptor {
        id: t_node_id,
        name: Some(s_node_id),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_node_id,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: t_nz,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: nid_js,
    });
    let mut r_nid_js = base_facts(t_ref_node_id);
    r_nid_js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.intern_type(TypeDescriptor {
        id: t_ref_node_id,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_node_id,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: r_nid_js,
    });

    // Option<NodeId> -> SpecializedEnumRepr::ZeroNicheU32.
    let mut on_js = base_facts(t_opt_node);
    on_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(TypeDescriptor {
        id: t_opt_node,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 3,
            },
            args: vec![t_node_id],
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
                            ty: t_node_id,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Niche(Niche {
                    untagged_variant: VariantIdx(1),
                    niche_field: vec![FieldIdx(0)],
                    niche_start: 0,
                    valid_range: (0, u128::from(u32::MAX)),
                }),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: on_js,
    });
    interns.types.set_specialized_enum_repr(
        t_opt_node,
        SpecializedEnumRepr::ZeroNicheU32 {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
            some_field: FieldIdx(0),
        },
    );

    // Option<Option<NodeId>> -> SpecializedEnumRepr::NullNiche (cleanly disjoint from 0!).
    let mut oon_js = base_facts(t_opt_opt_node);
    oon_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(TypeDescriptor {
        id: t_opt_opt_node,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 4,
            },
            args: vec![t_opt_node],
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
                            ty: t_opt_node,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: oon_js,
    });
    interns.types.set_specialized_enum_repr(
        t_opt_opt_node,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    // enum Source { Signal(NodeId), Computed(NodeId) } -> TaggedInt Wide32 (stride = 2).
    let mut src_js = base_facts(t_source);
    src_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(TypeDescriptor {
        id: t_source,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 5,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_signal,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_node_id,
                            offset: 4,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_computed,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_node_id,
                            offset: 4,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: src_js,
    });
    let src_ti = TaggedIntRepr::try_new(&[
        TaggedIntVariant::payload(TaggedIntPayloadKind::U32, FieldIdx(0)).unwrap(),
        TaggedIntVariant::payload(TaggedIntPayloadKind::U32, FieldIdx(0)).unwrap(),
    ])
    .unwrap();
    interns
        .types
        .set_specialized_enum_repr(t_source, SpecializedEnumRepr::TaggedInt(src_ti));

    // Option<Source> -> NullNiche (disjoint from JS number!).
    let mut osrc_js = base_facts(t_opt_source);
    osrc_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(TypeDescriptor {
        id: t_opt_source,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 6,
            },
            args: vec![t_source],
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
                            ty: t_source,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: osrc_js,
    });
    interns.types.set_specialized_enum_repr(
        t_opt_source,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    // 9-variant Wide32 mixed TaggedInt enum (stride = 16, mask = 15, shift = 4):
    // Empty | Flag(bool) | B8(u8) | S8(i8) | B16(u16) | S16(i16) | Ch(char) | U(u32) | I(i32)
    let mut wide9_js = base_facts(t_wide9);
    wide9_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    let mk_v = |name: mires_object::jir::interns::StrId, discr: i128, ty: Option<TypeId>| {
        VariantDescriptor {
            name,
            fields: match ty {
                None => IndexVec::new(),
                Some(t) => IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: t,
                    offset: 4,
                }]),
            },
            logical_discr: discr,
        }
    };
    interns.intern_type(TypeDescriptor {
        id: t_wide9,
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
                variants: IndexVec::from(vec![
                    mk_v(s_empty, 0, None),
                    mk_v(s_flag, 1, Some(t_bool)),
                    mk_v(s_b8, 2, Some(t_u8)),
                    mk_v(s_s8, 3, Some(t_i8)),
                    mk_v(s_b16, 4, Some(t_u16)),
                    mk_v(s_s16, 5, Some(t_i16)),
                    mk_v(s_ch, 6, Some(t_char)),
                    mk_v(s_u, 7, Some(t_u32)),
                    mk_v(s_i, 8, Some(t_i32)),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: wide9_js,
    });
    let wide9_ti = TaggedIntRepr::try_new(&[
        TaggedIntVariant::unit(),
        TaggedIntVariant::payload(TaggedIntPayloadKind::Bool, FieldIdx(0)).unwrap(),
        TaggedIntVariant::payload(TaggedIntPayloadKind::U8, FieldIdx(0)).unwrap(),
        TaggedIntVariant::payload(TaggedIntPayloadKind::I8, FieldIdx(0)).unwrap(),
        TaggedIntVariant::payload(TaggedIntPayloadKind::U16, FieldIdx(0)).unwrap(),
        TaggedIntVariant::payload(TaggedIntPayloadKind::I16, FieldIdx(0)).unwrap(),
        TaggedIntVariant::payload(TaggedIntPayloadKind::Char, FieldIdx(0)).unwrap(),
        TaggedIntVariant::payload(TaggedIntPayloadKind::U32, FieldIdx(0)).unwrap(),
        TaggedIntVariant::payload(TaggedIntPayloadKind::I32, FieldIdx(0)).unwrap(),
    ])
    .unwrap();
    interns
        .types
        .set_specialized_enum_repr(t_wide9, SpecializedEnumRepr::TaggedInt(wide9_ti));

    // 4-variant Small-mode TaggedInt enum (stride = 4, shift = 2): UnitA | UnitB | Tiny(i8) | Code(char)
    let mut small4_js = base_facts(t_small4);
    small4_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(TypeDescriptor {
        id: t_small4,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 8,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    mk_v(s_ua, 0, None),
                    mk_v(s_ub, 1, None),
                    mk_v(s_tiny, 2, Some(t_i8)),
                    mk_v(s_code, 3, Some(t_char)),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: small4_js,
    });
    let small4_ti = TaggedIntRepr::try_new(&[
        TaggedIntVariant::unit(),
        TaggedIntVariant::unit(),
        TaggedIntVariant::payload(TaggedIntPayloadKind::I8, FieldIdx(0)).unwrap(),
        TaggedIntVariant::payload(TaggedIntPayloadKind::Char, FieldIdx(0)).unwrap(),
    ])
    .unwrap();
    assert!(!small4_ti.is_wide32());
    interns
        .types
        .set_specialized_enum_repr(t_small4, SpecializedEnumRepr::TaggedInt(small4_ti));

    let item_id = |h: u64| ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: h,
        },
        instantiation: 0,
    };
    let mk_sig = |args: Vec<TypeId>, res: TypeId| Signature {
        abi: AbiSignature {
            parameters: args.len() as u16,
            ..AbiSignature::default()
        },
        arguments: args,
        result: res,
    };

    // --- 1. ZeroNicheU32 construct + unwrap + Option<Option<NodeId>> classify ---
    let mut b_zn_mk = FuncBuilder::new(item_id(10), mk_sig(vec![t_u32, t_node_id], t_opt_node));
    let k0 = b_zn_mk.param(t_u32, OriginId(0));
    let p0 = b_zn_mk.param(t_node_id, OriginId(0));
    let bb_n = b_zn_mk.block();
    let bb_s = b_zn_mk.block();
    b_zn_mk.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: k0,
            scrut_ty: t_u32,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget::bare(bb_n),
            }],
            default: BlockTarget::bare(bb_s),
        },
    );
    let r_n = b_zn_mk.op(
        bb_n,
        OpKind::Aggregate {
            ty: t_opt_node,
            variant: 0,
            active_field: None,
            fields: Vec::new(),
        },
        t_opt_node,
        OriginId(0),
    );
    b_zn_mk.terminate(bb_n, RTerm::Return(Some(r_n)));
    let r_s = b_zn_mk.op(
        bb_s,
        OpKind::Aggregate {
            ty: t_opt_node,
            variant: 1,
            active_field: None,
            fields: vec![p0],
        },
        t_opt_node,
        OriginId(0),
    );
    b_zn_mk.terminate(bb_s, RTerm::Return(Some(r_s)));
    let js_zn_mk = render_and_verify_func("mk_opt_node", &b_zn_mk.finish(), &interns, None, None);

    let mut b_zn_sw = FuncBuilder::new(item_id(11), mk_sig(vec![t_opt_node], t_u32));
    let zv = b_zn_sw.param(t_opt_node, OriginId(0));
    let zd = b_zn_sw.op(
        FuncBuilder::ENTRY,
        OpKind::Discriminant(zv),
        t_u32,
        OriginId(0),
    );
    let z_none = b_zn_sw.block();
    let z_some = b_zn_sw.block();
    b_zn_sw.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: zd,
            scrut_ty: t_u32,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget::bare(z_none),
            }],
            default: BlockTarget::bare(z_some),
        },
    );
    let c999 = b_zn_sw.op(
        z_none,
        OpKind::Const(ConstTree::Scalar {
            bits: 999,
            width: IntWidth::W32,
        }),
        t_u32,
        OriginId(0),
    );
    b_zn_sw.terminate(z_none, RTerm::Return(Some(c999)));
    let z_pay = b_zn_sw.op(
        z_some,
        OpKind::Field {
            base: zv,
            variant: Some(1),
            field: 0,
        },
        t_node_id,
        OriginId(0),
    );
    b_zn_sw.terminate(z_some, RTerm::Return(Some(z_pay)));
    let js_zn_sw = render_and_verify_func("eval_opt_node", &b_zn_sw.finish(), &interns, None, None);

    let mut b_oon_mk =
        FuncBuilder::new(item_id(12), mk_sig(vec![t_u32, t_opt_node], t_opt_opt_node));
    let ok0 = b_oon_mk.param(t_u32, OriginId(0));
    let op0 = b_oon_mk.param(t_opt_node, OriginId(0));
    let ob_n = b_oon_mk.block();
    let ob_s = b_oon_mk.block();
    b_oon_mk.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: ok0,
            scrut_ty: t_u32,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget::bare(ob_n),
            }],
            default: BlockTarget::bare(ob_s),
        },
    );
    let or_n = b_oon_mk.op(
        ob_n,
        OpKind::Aggregate {
            ty: t_opt_opt_node,
            variant: 0,
            active_field: None,
            fields: Vec::new(),
        },
        t_opt_opt_node,
        OriginId(0),
    );
    b_oon_mk.terminate(ob_n, RTerm::Return(Some(or_n)));
    let or_s = b_oon_mk.op(
        ob_s,
        OpKind::Aggregate {
            ty: t_opt_opt_node,
            variant: 1,
            active_field: None,
            fields: vec![op0],
        },
        t_opt_opt_node,
        OriginId(0),
    );
    b_oon_mk.terminate(ob_s, RTerm::Return(Some(or_s)));
    let js_oon_mk =
        render_and_verify_func("mk_opt_opt_node", &b_oon_mk.finish(), &interns, None, None);

    let mut b_oon_sw = FuncBuilder::new(item_id(13), mk_sig(vec![t_opt_opt_node], t_u32));
    let oov = b_oon_sw.param(t_opt_opt_node, OriginId(0));
    let ood = b_oon_sw.op(
        FuncBuilder::ENTRY,
        OpKind::Discriminant(oov),
        t_u32,
        OriginId(0),
    );
    let oo_none = b_oon_sw.block();
    let oo_some = b_oon_sw.block();
    let oo_some_none = b_oon_sw.block();
    let oo_some_some = b_oon_sw.block();
    b_oon_sw.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: ood,
            scrut_ty: t_u32,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget::bare(oo_none),
            }],
            default: BlockTarget::bare(oo_some),
        },
    );
    let c10 = b_oon_sw.op(
        oo_none,
        OpKind::Const(ConstTree::Scalar {
            bits: 10,
            width: IntWidth::W32,
        }),
        t_u32,
        OriginId(0),
    );
    b_oon_sw.terminate(oo_none, RTerm::Return(Some(c10)));
    let inner_v = b_oon_sw.op(
        oo_some,
        OpKind::Field {
            base: oov,
            variant: Some(1),
            field: 0,
        },
        t_opt_node,
        OriginId(0),
    );
    let inner_d = b_oon_sw.op(oo_some, OpKind::Discriminant(inner_v), t_u32, OriginId(0));
    b_oon_sw.terminate(
        oo_some,
        RTerm::Switch {
            scrut: inner_d,
            scrut_ty: t_u32,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget::bare(oo_some_none),
            }],
            default: BlockTarget::bare(oo_some_some),
        },
    );
    let c20 = b_oon_sw.op(
        oo_some_none,
        OpKind::Const(ConstTree::Scalar {
            bits: 20,
            width: IntWidth::W32,
        }),
        t_u32,
        OriginId(0),
    );
    b_oon_sw.terminate(oo_some_none, RTerm::Return(Some(c20)));
    let inner_pay = b_oon_sw.op(
        oo_some_some,
        OpKind::Field {
            base: inner_v,
            variant: Some(1),
            field: 0,
        },
        t_node_id,
        OriginId(0),
    );
    b_oon_sw.terminate(oo_some_some, RTerm::Return(Some(inner_pay)));
    let js_oon_sw = render_and_verify_func(
        "eval_opt_opt_node",
        &b_oon_sw.finish(),
        &interns,
        None,
        None,
    );

    // --- 2. TaggedInt Wide32 Source { Signal(NodeId), Computed(NodeId) } + Option<Source> ---
    let mut b_src_mk = FuncBuilder::new(item_id(14), mk_sig(vec![t_u32, t_node_id], t_source));
    let sk = b_src_mk.param(t_u32, OriginId(0));
    let sp = b_src_mk.param(t_node_id, OriginId(0));
    let bb_sig = b_src_mk.block();
    let bb_cmp = b_src_mk.block();
    b_src_mk.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: sk,
            scrut_ty: t_u32,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget::bare(bb_sig),
            }],
            default: BlockTarget::bare(bb_cmp),
        },
    );
    let v_sig = b_src_mk.op(
        bb_sig,
        OpKind::Aggregate {
            ty: t_source,
            variant: 0,
            active_field: None,
            fields: vec![sp],
        },
        t_source,
        OriginId(0),
    );
    b_src_mk.terminate(bb_sig, RTerm::Return(Some(v_sig)));
    let v_cmp = b_src_mk.op(
        bb_cmp,
        OpKind::Aggregate {
            ty: t_source,
            variant: 1,
            active_field: None,
            fields: vec![sp],
        },
        t_source,
        OriginId(0),
    );
    b_src_mk.terminate(bb_cmp, RTerm::Return(Some(v_cmp)));
    let js_src_mk = render_and_verify_func("mk_source", &b_src_mk.finish(), &interns, None, None);

    let mut b_src_sw = FuncBuilder::new(item_id(15), mk_sig(vec![t_source], t_u32));
    let sv = b_src_sw.param(t_source, OriginId(0));
    let sd = b_src_sw.op(
        FuncBuilder::ENTRY,
        OpKind::Discriminant(sv),
        t_u32,
        OriginId(0),
    );
    let sb_sig = b_src_sw.block();
    let sb_cmp = b_src_sw.block();
    b_src_sw.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: sd,
            scrut_ty: t_u32,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget::bare(sb_sig),
            }],
            default: BlockTarget::bare(sb_cmp),
        },
    );
    let p_sig = b_src_sw.op(
        sb_sig,
        OpKind::Field {
            base: sv,
            variant: Some(0),
            field: 0,
        },
        t_node_id,
        OriginId(0),
    );
    b_src_sw.terminate(sb_sig, RTerm::Return(Some(p_sig)));
    let p_cmp = b_src_sw.op(
        sb_cmp,
        OpKind::Field {
            base: sv,
            variant: Some(1),
            field: 0,
        },
        t_node_id,
        OriginId(0),
    );
    b_src_sw.terminate(sb_cmp, RTerm::Return(Some(p_cmp)));
    let js_src_sw =
        render_and_verify_func("unwrap_source", &b_src_sw.finish(), &interns, None, None);

    let mut b_src_cl = FuncBuilder::new(item_id(16), mk_sig(vec![t_source], t_source));
    let cl_in = b_src_cl.param(t_source, OriginId(0));
    let cl_out = b_src_cl.op(
        FuncBuilder::ENTRY,
        OpKind::Copy(cl_in),
        t_source,
        OriginId(0),
    );
    b_src_cl.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cl_out)));
    let js_src_cl =
        render_and_verify_func("clone_source", &b_src_cl.finish(), &interns, None, None);

    let mut b_src_d = FuncBuilder::new(item_id(17), mk_sig(vec![t_source], t_u32));
    let d_in = b_src_d.param(t_source, OriginId(0));
    let d_out = b_src_d.op(
        FuncBuilder::ENTRY,
        OpKind::Discriminant(d_in),
        t_u32,
        OriginId(0),
    );
    b_src_d.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(d_out)));
    let js_src_d = render_and_verify_func("source_discr", &b_src_d.finish(), &interns, None, None);

    // Option<Source> NullNiche construct + classify.
    let mut b_osrc = FuncBuilder::new(item_id(18), mk_sig(vec![t_opt_source], t_u32));
    let osv = b_osrc.param(t_opt_source, OriginId(0));
    let osd = b_osrc.op(
        FuncBuilder::ENTRY,
        OpKind::Discriminant(osv),
        t_u32,
        OriginId(0),
    );
    let os_n = b_osrc.block();
    let os_s = b_osrc.block();
    b_osrc.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: osd,
            scrut_ty: t_u32,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget::bare(os_n),
            }],
            default: BlockTarget::bare(os_s),
        },
    );
    let c77 = b_osrc.op(
        os_n,
        OpKind::Const(ConstTree::Scalar {
            bits: 77,
            width: IntWidth::W32,
        }),
        t_u32,
        OriginId(0),
    );
    b_osrc.terminate(os_n, RTerm::Return(Some(c77)));
    let os_inner = b_osrc.op(
        os_s,
        OpKind::Field {
            base: osv,
            variant: Some(1),
            field: 0,
        },
        t_source,
        OriginId(0),
    );
    let os_inner_d = b_osrc.op(os_s, OpKind::Discriminant(os_inner), t_u32, OriginId(0));
    b_osrc.terminate(os_s, RTerm::Return(Some(os_inner_d)));
    let js_osrc = render_and_verify_func("eval_opt_source", &b_osrc.finish(), &interns, None, None);

    // MIR field-by-field assembly through transparent NodeId/NonZeroU32 + shared payload borrow!
    let lower_full_mir = |name: &str, body: &Body| -> String {
        let ssa = crate::lower::ssa::build(body, None, &interns.types, &interns)
            .expect("MIR->SSA for TaggedInt must succeed");
        let js_name = JsName::from(name);
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(ssa.item));
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let plans = crate::lower::WholeProgramPlans::default();
        let input = crate::lower::LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(body),
            origins: None,
            origin_object: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            plans: &plans,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::default(),
            ascii: None,
        };
        let lowered = crate::lower::lower_func_probe(&input, &ssa)
            .expect("full function lowering for TaggedInt must succeed");
        let cfg = crate::lower::js::verify_ast::VerifyConfig::default();
        if let Err(errs) = crate::lower::js::verify_ast::verify_decl(&lowered.decl, &cfg) {
            panic!(
                "verify_ast failed for `{name}`:\n{}\nJS:\n{}",
                crate::lower::js::verify_ast::format_errors(&errs),
                jsast::stmt_to_string(&lowered.decl),
            );
        }
        jsast::stmt_to_string(&lowered.decl)
    };

    let mir_assemble_computed = FnBody {
        item: item_id(19),
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: t_source,
            },
            Local {
                role: LocalRole::Argument,
                ty: t_u32,
            },
        ]),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![
                Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: vec![
                                Projection::Downcast {
                                    variant: VariantIdx(1),
                                },
                                Projection::Field {
                                    field: FieldIdx(0),
                                    ty: t_node_id,
                                },
                                Projection::Field {
                                    field: FieldIdx(0),
                                    ty: t_nz,
                                },
                                Projection::Field {
                                    field: FieldIdx(0),
                                    ty: t_u32,
                                },
                            ],
                            ty: t_u32,
                        },
                        value: Rvalue::Use(Operand {
                            ty: t_u32,
                            kind: OperandKind::Copy(Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: t_u32,
                            }),
                        }),
                    },
                },
                Statement {
                    kind: StatementKind::SetDiscriminant {
                        place: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: t_source,
                        },
                        variant: VariantIdx(1),
                    },
                },
            ],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: mk_sig(vec![t_u32], t_source),
    };
    let js_mir_assemble = lower_full_mir(
        "mir_assemble_computed",
        &Body::Function(mir_assemble_computed),
    );

    let mir_shared_borrow = FnBody {
        item: item_id(20),
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: t_node_id,
            },
            Local {
                role: LocalRole::Argument,
                ty: t_source,
            },
            Local {
                role: LocalRole::Temporary,
                ty: t_ref_node_id,
            },
        ]),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![
                Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(2),
                            projection: Vec::new(),
                            ty: t_ref_node_id,
                        },
                        value: Rvalue::Reference {
                            kind: BorrowKind::Shared,
                            place: Place {
                                local: LocalId(1),
                                projection: vec![
                                    Projection::Downcast {
                                        variant: VariantIdx(1),
                                    },
                                    Projection::Field {
                                        field: FieldIdx(0),
                                        ty: t_node_id,
                                    },
                                ],
                                ty: t_node_id,
                            },
                        },
                    },
                },
                Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: t_node_id,
                        },
                        value: Rvalue::Use(Operand {
                            ty: t_node_id,
                            kind: OperandKind::Copy(Place {
                                local: LocalId(2),
                                projection: vec![Projection::Deref],
                                ty: t_node_id,
                            }),
                        }),
                    },
                },
            ],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: mk_sig(vec![t_source], t_node_id),
    };
    let js_mir_borrow = lower_full_mir("mir_borrow_computed", &Body::Function(mir_shared_borrow));

    // --- 3. 9-variant mixed Wide32 TaggedInt enum ---
    let mut b_w9_mk = FuncBuilder::new(
        item_id(21),
        mk_sig(
            vec![
                t_u32, t_bool, t_u8, t_i8, t_u16, t_i16, t_char, t_u32, t_i32,
            ],
            t_wide9,
        ),
    );
    let wk = b_w9_mk.param(t_u32, OriginId(0));
    let w_b = b_w9_mk.param(t_bool, OriginId(0));
    let w_u8 = b_w9_mk.param(t_u8, OriginId(0));
    let w_i8 = b_w9_mk.param(t_i8, OriginId(0));
    let w_u16 = b_w9_mk.param(t_u16, OriginId(0));
    let w_i16 = b_w9_mk.param(t_i16, OriginId(0));
    let w_ch = b_w9_mk.param(t_char, OriginId(0));
    let w_u32 = b_w9_mk.param(t_u32, OriginId(0));
    let w_i32 = b_w9_mk.param(t_i32, OriginId(0));
    let w_params = [
        None,
        Some(w_b),
        Some(w_u8),
        Some(w_i8),
        Some(w_u16),
        Some(w_i16),
        Some(w_ch),
        Some(w_u32),
        Some(w_i32),
    ];
    let w_blks: Vec<_> = (0..9).map(|_| b_w9_mk.block()).collect();
    b_w9_mk.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: wk,
            scrut_ty: t_u32,
            cases: (0..8)
                .map(|i| SwitchCase {
                    value: i as u128,
                    target: BlockTarget::bare(w_blks[i]),
                })
                .collect(),
            default: BlockTarget::bare(w_blks[8]),
        },
    );
    for (vi, &bb) in w_blks.iter().enumerate() {
        let fields = w_params[vi].into_iter().collect();
        let agg = b_w9_mk.op(
            bb,
            OpKind::Aggregate {
                ty: t_wide9,
                variant: vi as u32,
                active_field: None,
                fields,
            },
            t_wide9,
            OriginId(0),
        );
        b_w9_mk.terminate(bb, RTerm::Return(Some(agg)));
    }
    let js_w9_mk = render_and_verify_func("mk_wide9", &b_w9_mk.finish(), &interns, None, None);

    // Individual extractors for each wide9 variant so JS asserts exact decoded type/value!
    let mut wide9_extract_js = String::new();
    let w9_field_tys = [
        (1u32, t_bool, "ext_w9_bool"),
        (2, t_u8, "ext_w9_u8"),
        (3, t_i8, "ext_w9_i8"),
        (4, t_u16, "ext_w9_u16"),
        (5, t_i16, "ext_w9_i16"),
        (6, t_char, "ext_w9_char"),
        (7, t_u32, "ext_w9_u32"),
        (8, t_i32, "ext_w9_i32"),
    ];
    for (idx, &(vi, fty, fn_name)) in w9_field_tys.iter().enumerate() {
        let mut be = FuncBuilder::new(item_id(30 + idx as u64), mk_sig(vec![t_wide9], fty));
        let vin = be.param(t_wide9, OriginId(0));
        let fout = be.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: vin,
                variant: Some(vi),
                field: 0,
            },
            fty,
            OriginId(0),
        );
        be.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(fout)));
        wide9_extract_js.push_str(&render_and_verify_func(
            fn_name,
            &be.finish(),
            &interns,
            None,
            None,
        ));
        wide9_extract_js.push('\n');
    }
    let mut b_w9_d = FuncBuilder::new(item_id(40), mk_sig(vec![t_wide9], t_u32));
    let w9_in = b_w9_d.param(t_wide9, OriginId(0));
    let w9_d = b_w9_d.op(
        FuncBuilder::ENTRY,
        OpKind::Discriminant(w9_in),
        t_u32,
        OriginId(0),
    );
    b_w9_d.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(w9_d)));
    let js_w9_d = render_and_verify_func("wide9_discr", &b_w9_d.finish(), &interns, None, None);

    // --- 4. 4-variant Small-mode TaggedInt enum (pure bit-shifts, ZERO Math.floor!) ---
    let mut b_s4_mk = FuncBuilder::new(item_id(41), mk_sig(vec![t_u32, t_i8, t_char], t_small4));
    let s4k = b_s4_mk.param(t_u32, OriginId(0));
    let s4_i8 = b_s4_mk.param(t_i8, OriginId(0));
    let s4_ch = b_s4_mk.param(t_char, OriginId(0));
    let s4_blks: Vec<_> = (0..4).map(|_| b_s4_mk.block()).collect();
    b_s4_mk.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: s4k,
            scrut_ty: t_u32,
            cases: (0..3)
                .map(|i| SwitchCase {
                    value: i as u128,
                    target: BlockTarget::bare(s4_blks[i]),
                })
                .collect(),
            default: BlockTarget::bare(s4_blks[3]),
        },
    );
    for (vi, fields) in [vec![], vec![], vec![s4_i8], vec![s4_ch]]
        .into_iter()
        .enumerate()
    {
        let agg = b_s4_mk.op(
            s4_blks[vi],
            OpKind::Aggregate {
                ty: t_small4,
                variant: vi as u32,
                active_field: None,
                fields,
            },
            t_small4,
            OriginId(0),
        );
        b_s4_mk.terminate(s4_blks[vi], RTerm::Return(Some(agg)));
    }
    let js_s4_mk = render_and_verify_func("mk_small4", &b_s4_mk.finish(), &interns, None, None);

    let mut b_s4_i8 = FuncBuilder::new(item_id(42), mk_sig(vec![t_small4], t_i8));
    let p_s4 = b_s4_i8.param(t_small4, OriginId(0));
    let o_s4 = b_s4_i8.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: p_s4,
            variant: Some(2),
            field: 0,
        },
        t_i8,
        OriginId(0),
    );
    b_s4_i8.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(o_s4)));
    let js_s4_i8 = render_and_verify_func("ext_small4_i8", &b_s4_i8.finish(), &interns, None, None);

    let mut b_s4_ch = FuncBuilder::new(item_id(43), mk_sig(vec![t_small4], t_char));
    let p_s4c = b_s4_ch.param(t_small4, OriginId(0));
    let o_s4c = b_s4_ch.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: p_s4c,
            variant: Some(3),
            field: 0,
        },
        t_char,
        OriginId(0),
    );
    b_s4_ch.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(o_s4c)));
    let js_s4_ch =
        render_and_verify_func("ext_small4_char", &b_s4_ch.finish(), &interns, None, None);

    // --- 5. ZeroNicheU32 scalar transmutes: u32 <-> Option<NodeId> and i32 <-> Option<NodeId> ---
    let mut b_zn_from_u32 = FuncBuilder::new(item_id(44), mk_sig(vec![t_u32], t_opt_node));
    let p_u32_zn = b_zn_from_u32.param(t_u32, OriginId(0));
    let o_zn_from_u32 = b_zn_from_u32.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: mires_object::jir::semantic::CastKind::Transmute,
            v: p_u32_zn,
            from: t_u32,
            to: t_opt_node,
        },
        t_opt_node,
        OriginId(0),
    );
    b_zn_from_u32.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(o_zn_from_u32)));
    let js_zn_from_u32 =
        render_and_verify_func("zn_from_u32", &b_zn_from_u32.finish(), &interns, None, None);

    let mut b_zn_to_u32 = FuncBuilder::new(item_id(45), mk_sig(vec![t_opt_node], t_u32));
    let p_zn_u32 = b_zn_to_u32.param(t_opt_node, OriginId(0));
    let o_zn_to_u32 = b_zn_to_u32.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: mires_object::jir::semantic::CastKind::Transmute,
            v: p_zn_u32,
            from: t_opt_node,
            to: t_u32,
        },
        t_u32,
        OriginId(0),
    );
    b_zn_to_u32.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(o_zn_to_u32)));
    let js_zn_to_u32 =
        render_and_verify_func("zn_to_u32", &b_zn_to_u32.finish(), &interns, None, None);

    let mut b_zn_from_i32 = FuncBuilder::new(item_id(46), mk_sig(vec![t_i32], t_opt_node));
    let p_i32_zn = b_zn_from_i32.param(t_i32, OriginId(0));
    let o_zn_from_i32 = b_zn_from_i32.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: mires_object::jir::semantic::CastKind::Transmute,
            v: p_i32_zn,
            from: t_i32,
            to: t_opt_node,
        },
        t_opt_node,
        OriginId(0),
    );
    b_zn_from_i32.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(o_zn_from_i32)));
    let js_zn_from_i32 =
        render_and_verify_func("zn_from_i32", &b_zn_from_i32.finish(), &interns, None, None);

    let mut b_zn_to_i32 = FuncBuilder::new(item_id(47), mk_sig(vec![t_opt_node], t_i32));
    let p_zn_i32 = b_zn_to_i32.param(t_opt_node, OriginId(0));
    let o_zn_to_i32 = b_zn_to_i32.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: mires_object::jir::semantic::CastKind::Transmute,
            v: p_zn_i32,
            from: t_opt_node,
            to: t_i32,
        },
        t_i32,
        OriginId(0),
    );
    b_zn_to_i32.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(o_zn_to_i32)));
    let js_zn_to_i32 =
        render_and_verify_func("zn_to_i32", &b_zn_to_i32.finish(), &interns, None, None);

    // Codegen invariants:
    for (label, js) in [
        ("mk_opt_node", &js_zn_mk),
        ("eval_opt_node", &js_zn_sw),
        ("zn_from_u32", &js_zn_from_u32),
        ("zn_to_u32", &js_zn_to_u32),
        ("zn_from_i32", &js_zn_from_i32),
        ("zn_to_i32", &js_zn_to_i32),
        ("mk_source", &js_src_mk),
        ("unwrap_source", &js_src_sw),
        ("clone_source", &js_src_cl),
        ("source_discr", &js_src_d),
        ("mir_assemble_computed", &js_mir_assemble),
        ("mir_borrow_computed", &js_mir_borrow),
        ("mk_small4", &js_s4_mk),
        ("ext_small4_i8", &js_s4_i8),
        ("ext_small4_char", &js_s4_ch),
    ] {
        assert!(
            !js.contains("TAG"),
            "{label} must emit ZERO TAG wrapper objects:\n{js}"
        );
    }
    assert!(
        !js_zn_mk.contains("null") && !js_zn_sw.contains("null"),
        "ZeroNicheU32 must use raw 0 (ZERO null checks/literals):\nmk:\n{js_zn_mk}\nsw:\n{js_zn_sw}"
    );
    assert!(
        js_zn_sw.contains("=== 0") || js_zn_sw.contains("!== 0"),
        "ZeroNicheU32 branch must test `=== 0` / `!== 0`:\n{js_zn_sw}"
    );
    assert!(
        !js_zn_from_u32.contains("=>")
            && !js_zn_from_u32.contains("?")
            && !js_zn_to_u32.contains("=>")
            && !js_zn_to_u32.contains("?")
            && !js_zn_from_i32.contains("=>")
            && !js_zn_from_i32.contains("?")
            && !js_zn_to_i32.contains("=>")
            && !js_zn_to_i32.contains("?"),
        "ZeroNicheU32 scalar transmutes must fold identity without IIFE or ternary:\nfrom_u32:\n{js_zn_from_u32}\nto_u32:\n{js_zn_to_u32}\nfrom_i32:\n{js_zn_from_i32}\nto_i32:\n{js_zn_to_i32}"
    );
    assert!(
        !js_s4_mk.contains("Math.floor")
            && !js_s4_i8.contains("Math.floor")
            && !js_s4_ch.contains("Math.floor")
            && !js_src_sw.contains("Math.floor")
            && !js_mir_borrow.contains("Math.floor")
            && !wide9_extract_js.contains("Math.floor"),
        "ALL TaggedInt decodes (Small AND Wide32 U32/I32) must emit ZERO Math.floor:\nunwrap_source:\n{js_src_sw}\nmir_borrow:\n{js_mir_borrow}\nwide9:\n{wide9_extract_js}"
    );
    assert!(
        js_src_sw.contains(">>> 0")
            && js_mir_borrow.contains(">>> 0")
            && wide9_extract_js.contains(">>> 0")
            && wide9_extract_js.contains("| 0"),
        "Wide32 TaggedInt decode must emit Smi-preserving `>>> 0` for U32 and `| 0` for I32:\nunwrap_source:\n{js_src_sw}\nmir_borrow:\n{js_mir_borrow}\nwide9:\n{wide9_extract_js}"
    );
    assert!(
        js_src_cl.contains("return $v0;") && !js_src_cl.contains("TAG"),
        "Copy of TaggedInt must be identity with ZERO object allocation:\n{js_src_cl}"
    );

    let script = format!(
        r#"
const assert = require("node:assert/strict");
{js_zn_mk}
{js_zn_sw}
{js_oon_mk}
{js_oon_sw}
{js_src_mk}
{js_src_sw}
{js_src_cl}
{js_src_d}
{js_osrc}
{js_mir_assemble}
{js_mir_borrow}
{js_w9_mk}
{js_w9_d}
{wide9_extract_js}
{js_s4_mk}
{js_s4_i8}
{js_s4_ch}
{js_zn_from_u32}
{js_zn_to_u32}
{js_zn_from_i32}
{js_zn_to_i32}

// 1. ZeroNicheU32: raw 0 for None, raw u32 for Some
assert.strictEqual(mk_opt_node(0, 0), 0);
assert.strictEqual(mk_opt_node(1, 1), 1);
assert.strictEqual(mk_opt_node(1, 0x80000000), 2147483648);
assert.strictEqual(mk_opt_node(1, 0xFFFFFFFF), 4294967295);
assert.strictEqual(eval_opt_node(0), 999);
assert.strictEqual(eval_opt_node(1), 1);
assert.strictEqual(eval_opt_node(2147483648), 2147483648);
assert.strictEqual(eval_opt_node(4294967295), 4294967295);
for (const x of [0, 1, 0x3FFFFFFF, 0x40000000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF]) {{
  assert.ok(Object.is(zn_from_u32(x), x));
  assert.ok(Object.is(zn_to_u32(x), x));
}}
for (const x of [-2147483648, -1, 0, 1, 2147483647]) {{
  const u = x >>> 0;
  assert.ok(Object.is(zn_from_i32(x), u));
  assert.ok(Object.is(zn_to_i32(u), x));
}}

// 2. Option<Option<NodeId>> NullNiche: null vs 0 vs n cleanly disjoint!
const ooNone = mk_opt_opt_node(0, 0);
const ooSomeNone = mk_opt_opt_node(1, 0);
const ooSomeMax = mk_opt_opt_node(1, 4294967295);
assert.strictEqual(ooNone, null);
assert.strictEqual(ooSomeNone, 0);
assert.strictEqual(ooSomeMax, 4294967295);
assert.strictEqual(eval_opt_opt_node(ooNone), 10);
assert.strictEqual(eval_opt_opt_node(ooSomeNone), 20);
assert.strictEqual(eval_opt_opt_node(ooSomeMax), 4294967295);

// 3. TaggedInt Wide32 Source {{ Signal(NodeId), Computed(NodeId) }}
for (const n of [0, 1, 42, 0x3FFFFFFF, 0x40000000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF]) {{
  const s = mk_source(0, n);
  const c = mk_source(1, n);
  assert.strictEqual(typeof s, "number");
  assert.strictEqual(typeof c, "number");
  assert.strictEqual(source_discr(s), 0);
  assert.strictEqual(source_discr(c), 1);
  assert.ok(Object.is(unwrap_source(s), n));
  assert.ok(Object.is(unwrap_source(c), n));
  assert.strictEqual(clone_source(s), s);
  assert.strictEqual(clone_source(c), c);
  assert.strictEqual(mir_assemble_computed(n), c);
  assert.ok(Object.is(mir_borrow_computed(c), n));
  assert.strictEqual(eval_opt_source(s), 0);
  assert.strictEqual(eval_opt_source(c), 1);
}}
assert.strictEqual(eval_opt_source(null), 77);

// 4. 9-variant Wide32 mixed TaggedInt across all extreme values
assert.strictEqual(wide9_discr(mk_wide9(0, false, 0, 0, 0, 0, 0, 0, 0)), 0);
for (const b of [false, true]) {{
  const v = mk_wide9(1, b, 0, 0, 0, 0, 0, 0, 0);
  assert.strictEqual(wide9_discr(v), 1);
  assert.strictEqual(ext_w9_bool(v), b);
}}
for (const x of [0, 1, 127, 255]) {{
  const v = mk_wide9(2, false, x, 0, 0, 0, 0, 0, 0);
  assert.strictEqual(wide9_discr(v), 2);
  assert.strictEqual(ext_w9_u8(v), x);
}}
for (const x of [-128, -1, 0, 1, 127]) {{
  const v = mk_wide9(3, false, 0, x, 0, 0, 0, 0, 0);
  assert.strictEqual(wide9_discr(v), 3);
  assert.strictEqual(ext_w9_i8(v), x);
}}
for (const x of [0, 1, 32767, 65535]) {{
  const v = mk_wide9(4, false, 0, 0, x, 0, 0, 0, 0);
  assert.strictEqual(wide9_discr(v), 4);
  assert.strictEqual(ext_w9_u16(v), x);
}}
for (const x of [-32768, -1, 0, 1, 32767]) {{
  const v = mk_wide9(5, false, 0, 0, 0, x, 0, 0, 0);
  assert.strictEqual(wide9_discr(v), 5);
  assert.strictEqual(ext_w9_i16(v), x);
}}
for (const x of [0, 65, 0x1F980, 0x10FFFF]) {{
  const v = mk_wide9(6, false, 0, 0, 0, 0, x, 0, 0);
  assert.strictEqual(wide9_discr(v), 6);
  assert.strictEqual(ext_w9_char(v), x);
}}
for (const x of [0, 1, 0x3FFFFFFF, 0x40000000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF]) {{
  const v = mk_wide9(7, false, 0, 0, 0, 0, 0, x, 0);
  assert.strictEqual(wide9_discr(v), 7);
  assert.ok(Object.is(ext_w9_u32(v), x));
}}
for (const x of [-2147483648, -0x40000001, -0x40000000, -1, 0, 1, 0x3FFFFFFF, 0x40000000, 2147483647]) {{
  const v = mk_wide9(8, false, 0, 0, 0, 0, 0, 0, x);
  assert.strictEqual(wide9_discr(v), 8);
  assert.ok(Object.is(ext_w9_i32(v), x));
}}

// 5. 4-variant Small-mode TaggedInt (pure Smi bit-shifts)
assert.strictEqual(mk_small4(0, 0, 0), 0);
assert.strictEqual(mk_small4(1, 0, 0), 1);
for (const x of [-128, -1, 0, 127]) {{
  assert.strictEqual(ext_small4_i8(mk_small4(2, x, 0)), x);
}}
for (const x of [0, 0x1F980, 0x10FFFF]) {{
  assert.strictEqual(ext_small4_char(mk_small4(3, 0, x)), x);
}}
"#
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node executable must run");
    assert!(
        out.status.success(),
        "Node.js ZeroNicheU32 + TaggedInt execution test failed:\nstdout:\n{}\nstderr:\n{}\nscript:\n{script}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}
