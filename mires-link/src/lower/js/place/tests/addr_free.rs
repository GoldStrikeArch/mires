use std::num::NonZeroU64;

use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RBlock, RCallee, RTerm, Root, ValueId};
use mires_jsast::jsast;
use mires_object::index_vec::IndexVec;
use mires_object::item::JsName;
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AbiSignature, CallSemantic, CastKind, DefinitionId, ItemId, Signature,
};
use mires_object::jir::summary::ItemSummary;
use mires_object::jir::types::{
    FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm,
    TypeDescriptor, TypeId, TypeKind,
};

use super::vdef;
use crate::lower::js::JsCx;

const T_UNIT: TypeId = TypeId(1);
const T_U32: TypeId = TypeId(2);
const T_USIZE: TypeId = TypeId(3);
const T_INNER: TypeId = TypeId(4);
const T_OUTER: TypeId = TypeId(5);
const T_REF_INNER: TypeId = TypeId(6);
const T_REF_OUTER: TypeId = TypeId(7);

struct AddrFreeSyms {
    no_ret: StrId,
    may_ret: StrId,
    unknown: StrId,
}

fn addr_free_interns() -> (Interns, AddrFreeSyms) {
    let mut interns = Interns::default();
    let s_inner = interns.intern_str("Inner");
    let s_outer = interns.intern_str("Outer");
    let s_a = interns.intern_str("a");
    let s_pad = interns.intern_str("pad");
    let s_inner_f = interns.intern_str("inner");
    let syms = AddrFreeSyms {
        no_ret: interns.intern_str("safe_no_ret"),
        may_ret: interns.intern_str("safe_may_ret"),
        unknown: interns.intern_str("unknown_callee"),
    };

    let desc = |id, kind: TypeKind, size: u64, align: u64, indirect, ptr_form| {
        let int = match &kind {
            TypeKind::Integer { signed, width } => Some(IntFacts {
                signed: *signed,
                width: *width,
            }),
            _ => None,
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, NonZeroU64::new(align.max(1)).unwrap()),
            js: JsFacts {
                is_indirect: indirect,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: if let Some(__v) = int {
                    mires_object::jir::types::JsShape::Int(__v)
                } else if let Some(__v) = ptr_form {
                    mires_object::jir::types::JsShape::Pointer(__v)
                } else {
                    mires_object::jir::types::JsShape::Plain
                },
                is_freeze: false,
            },
        }
    };
    interns
        .types
        .insert(desc(T_UNIT, TypeKind::Tuple(Vec::new()), 0, 1, false, None));
    interns.types.insert(desc(
        T_U32,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        4,
        false,
        None,
    ));
    interns.types.insert(desc(
        T_USIZE,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        4,
        false,
        None,
    ));
    let inner_fields = vec![FieldDescriptor {
        key: FieldKey::Name(s_a),
        ty: T_U32,
        offset: 0,
    }];
    let inner_desc = desc(
        T_INNER,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 801,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_inner,
                fields: mires_object::index_vec::IndexVec::from(inner_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
        4,
        true,
        None,
    );
    interns.types.insert(inner_desc);
    let outer_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(s_pad),
            ty: T_U32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(s_inner_f),
            ty: T_INNER,
            offset: 8,
        },
    ];
    let outer_desc = desc(
        T_OUTER,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 802,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_outer,
                fields: mires_object::index_vec::IndexVec::from(outer_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        16,
        4,
        true,
        None,
    );
    interns.types.insert(outer_desc);
    interns.types.insert(desc(
        T_REF_INNER,
        TypeKind::Reference {
            pointee: T_INNER,
            mutable: false,
        },
        4,
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(desc(
        T_REF_OUTER,
        TypeKind::Reference {
            pointee: T_OUTER,
            mutable: false,
        },
        4,
        4,
        false,
        Some(PointerForm::Slot),
    ));

    (interns, syms)
}

fn addr_free_func(syms: &AddrFreeSyms, path_inner: &[Proj]) -> Func {
    let direct = |h, link_name| RCallee::Direct {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        },
        link_name,
    };

    // v1 = &(*outer).inner -> safe_no_ret(v1)                       => elide _track_field
    // v2 = &(*outer).inner -> safe_may_ret(v2) -> v3 -> Deref(v3)   => elide _track_field
    // v5 = &(*outer).inner -> safe_may_ret(v5) -> v6 -> PtrToInt    => MUST emit _track_field
    // v8 = &(*outer).inner -> unknown_callee(v8)                    => MUST emit _track_field
    Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 800,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![T_REF_OUTER],
            result: T_USIZE,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(T_REF_OUTER), // v0
            vdef(T_REF_INNER), // v1
            vdef(T_REF_INNER), // v2
            vdef(T_REF_INNER), // v3
            vdef(T_INNER),     // v4
            vdef(T_REF_INNER), // v5
            vdef(T_REF_INNER), // v6
            vdef(T_USIZE),     // v7
            vdef(T_REF_INNER), // v8
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: path_inner.to_vec(),
                        mutable: false,
                    },
                ),
                Op::effect(
                    OriginId(0),
                    OpKind::Call {
                        callee: direct(810, syms.no_ret),
                        args: vec![ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: path_inner.to_vec(),
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Call {
                        callee: direct(811, syms.may_ret),
                        args: vec![ValueId(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                Op::value(ValueId(4), OriginId(0), OpKind::Deref(ValueId(3))),
                Op::value(
                    ValueId(5),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: path_inner.to_vec(),
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(6),
                    OriginId(0),
                    OpKind::Call {
                        callee: direct(811, syms.may_ret),
                        args: vec![ValueId(5)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                Op::value(
                    ValueId(7),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(6),
                        from: T_REF_INNER,
                        to: T_USIZE,
                    },
                ),
                Op::value(
                    ValueId(8),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: path_inner.to_vec(),
                        mutable: false,
                    },
                ),
                Op::effect(
                    OriginId(0),
                    OpKind::Call {
                        callee: direct(812, syms.unknown),
                        args: vec![ValueId(8)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(7))),
        }]),
    }
}

#[test]
fn borrow_view_for_respects_addr_free_ref_params_and_tracks_may_ret_ptr_to_int() {
    let (interns, syms) = addr_free_interns();
    let path_inner = vec![
        Proj::Deref,
        Proj::Field {
            field: 1,
            ty: T_INNER,
        },
    ];
    let func = addr_free_func(&syms, &path_inner);

    let mut addr_free = crate::analysis::heap::AddrFreeRefParams::empty();
    addr_free
        .no_addr_no_ret
        .insert(JsName::from("safe_no_ret"), 1);
    addr_free
        .no_addr_may_ret
        .insert(JsName::from("safe_may_ret"), 1);
    let heap = crate::analysis::heap::HeapPlan::default().with_addr_free_ref_params(addr_free);

    let opts = crate::opts::Opts::default();
    let summary = ItemSummary::synthetic_available(JsName::from("addr_free_borrow_test"), None);
    let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let _plans_1 = crate::lower::WholeProgramPlans {
        heap: &heap,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = JsCx::for_test(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_1,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );

    let render = |cx: &mut JsCx<'_>, v| {
        jsast::expr_to_string(
            &cx.borrow_view_for(Some(v), &Root::Value(ValueId(0)), &path_inner, false)
                .expect("borrow_view_for"),
        )
    };

    let js_no_ret = render(&mut cx, ValueId(1));
    assert!(
        !js_no_ret.contains("__rt._track_field("),
        "NoAddrNoRet callee must elide _track_field: {js_no_ret}"
    );
    let js_may_ret_ok = render(&mut cx, ValueId(2));
    assert!(
        !js_may_ret_ok.contains("__rt._track_field("),
        "NoAddrMayRet callee with local-deref-only return must elide _track_field: {js_may_ret_ok}"
    );
    let js_may_ret_obs = render(&mut cx, ValueId(5));
    assert!(
        js_may_ret_obs.contains("__rt._track_field("),
        "NoAddrMayRet callee whose return feeds PtrToInt must keep _track_field: {js_may_ret_obs}"
    );
    let js_unknown = render(&mut cx, ValueId(8));
    assert!(
        js_unknown.contains("__rt._track_field("),
        "unverified callee must fail closed and emit _track_field: {js_unknown}"
    );
}
