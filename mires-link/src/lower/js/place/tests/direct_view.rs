use mires_jir_ssa::repr::{Func, Op, OpKind, RBlock, RCallee, RTerm, Root, ValueId};
use mires_jsast::jsast;
use mires_object::index_vec::IndexVec;
use mires_object::item::JsName;
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{AbiSignature, CallSemantic, DefinitionId, ItemId, Signature};
use mires_object::jir::summary::ItemSummary;
use mires_object::jir::types::{
    FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm,
    TransparentField, TypeDescriptor, TypeId, TypeKind,
};

use super::vdef;
use crate::lower::js::JsCx;

const T_U32: TypeId = TypeId(0);
const T_REF_U32: TypeId = TypeId(1);
const T_CLOSURE: TypeId = TypeId(2);
const T_REF_CLOSURE: TypeId = TypeId(3);
const T_MUT_CLOSURE: TypeId = TypeId(4);
const T_UNIT: TypeId = TypeId(5);
const T_CELL_WRAPPER: TypeId = TypeId(6);
const T_MUT_CELL_WRAPPER: TypeId = TypeId(7);

fn direct_view_interns() -> (Interns, StrId) {
    let mut interns = Interns::default();
    let s_cell = interns.intern_str("OpaqueCellWrapper");
    let s_callee = interns.intern_str("consume_ref");
    let mk = |id: TypeId, kind: TypeKind, size: u64, is_indirect: bool, pf: Option<PointerForm>| {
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
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap()),
            js: JsFacts {
                is_indirect,
                needs_clone: is_indirect,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: if let Some(__v) = int {
                    mires_object::jir::types::JsShape::Int(__v)
                } else if let Some(__v) = pf {
                    mires_object::jir::types::JsShape::Pointer(__v)
                } else {
                    mires_object::jir::types::JsShape::Plain
                },
                is_freeze: false,
            },
        }
    };

    interns.intern_type(mk(
        T_U32,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
        None,
    ));
    interns.intern_type(mk(
        T_REF_U32,
        TypeKind::Reference {
            mutable: false,
            pointee: T_U32,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    let mut closure_d = mk(
        T_CLOSURE,
        TypeKind::Closure {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 2,
            },
            upvars: vec![T_REF_U32],
            fn_pointer_shim: None,
        },
        4,
        false,
        None,
    );
    closure_d.js.transparent = Some(TransparentField {
        field: mires_object::jir::types::FieldIdx(0),
        ty: T_REF_U32,
    });
    closure_d.js.peeled = T_REF_U32;
    closure_d.js.shape = mires_object::jir::types::JsShape::PositionalFields(
        mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
            key: FieldKey::Transparent,
            ty: T_REF_U32,
            offset: 0,
        }]),
    );
    interns.intern_type(closure_d);
    interns.intern_type(mk(
        T_REF_CLOSURE,
        TypeKind::Reference {
            mutable: false,
            pointee: T_CLOSURE,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.intern_type(mk(
        T_MUT_CLOSURE,
        TypeKind::Reference {
            mutable: true,
            pointee: T_CLOSURE,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.intern_type(mk(T_UNIT, TypeKind::Tuple(vec![]), 0, false, None));
    let mut cell_d = mk(
        T_CELL_WRAPPER,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 6,
            },
            args: vec![],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_cell,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: T_U32,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        4,
        false,
        None,
    );
    cell_d.js.transparent = Some(TransparentField {
        field: mires_object::jir::types::FieldIdx(0),
        ty: T_U32,
    });
    cell_d.js.peeled = T_U32;
    interns.intern_type(cell_d);
    interns.intern_type(mk(
        T_MUT_CELL_WRAPPER,
        TypeKind::Reference {
            mutable: true,
            pointee: T_CELL_WRAPPER,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    (interns, s_callee)
}

fn direct_view_func(s_callee: StrId) -> Func {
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
    Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 901,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![T_REF_U32, T_U32],
            result: T_UNIT,
            abi: AbiSignature::default(),
        },
        values: IndexVec::from(vec![
            vdef(T_REF_U32),          // v0: param &u32
            vdef(T_CLOSURE),          // v1: sole-use 1-upvar closure aggregate
            vdef(T_MUT_CLOSURE),      // v2: &mut v1 (sole-use -> boxes cleanly!)
            vdef(T_CLOSURE),          // v3: multi-use Freeze closure aggregate
            vdef(T_REF_CLOSURE),      // v4: &v3 (Freeze shared -> boxes cleanly!)
            vdef(T_REF_CLOSURE),      // v5: second &v3
            vdef(T_U32),              // v6: param u32
            vdef(T_CELL_WRAPPER),     // v7: multi-use ADT wrapper
            vdef(T_MUT_CELL_WRAPPER), // v8: &mut v7 (aliased mut -> MUST decline!)
            vdef(T_U32),              // v9: later read of v7.inner (aliased!)
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(6)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::Aggregate {
                        ty: T_CLOSURE,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(0)],
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(1)),
                        path: vec![],
                        mutable: true,
                    },
                ),
                Op::effect(
                    OriginId(0),
                    OpKind::Call {
                        callee: direct(902, s_callee),
                        args: vec![ValueId(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Aggregate {
                        ty: T_CLOSURE,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(0)],
                    },
                ),
                Op::value(
                    ValueId(4),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(3)),
                        path: vec![],
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(5),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(3)),
                        path: vec![],
                        mutable: false,
                    },
                ),
                Op::effect(
                    OriginId(0),
                    OpKind::Call {
                        callee: direct(902, s_callee),
                        args: vec![ValueId(4), ValueId(5)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                Op::value(
                    ValueId(7),
                    OriginId(0),
                    OpKind::Aggregate {
                        ty: T_CELL_WRAPPER,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(6)],
                    },
                ),
                Op::value(
                    ValueId(8),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(7)),
                        path: vec![],
                        mutable: true,
                    },
                ),
                Op::effect(
                    OriginId(0),
                    OpKind::Call {
                        callee: direct(902, s_callee),
                        args: vec![ValueId(8)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                Op::value(
                    ValueId(9),
                    OriginId(0),
                    OpKind::Field {
                        base: ValueId(7),
                        variant: None,
                        field: 0,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    }
}

#[test]
fn direct_root_value_view_boxes_sole_use_and_freeze_and_fails_closed_on_aliased_mut() {
    let (interns, s_callee) = direct_view_interns();
    let func = direct_view_func(s_callee);

    let opts = crate::opts::Opts::default();
    let summary = ItemSummary::synthetic_available(JsName::from("direct_view_test"), None);
    let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let mut cx = JsCx::for_test(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig::default(),
    );

    let sole_mut = jsast::expr_to_string(
        &cx.borrow_view_for(Some(ValueId(2)), &Root::Value(ValueId(1)), &[], true)
            .expect("sole-use &mut closure aggregate must box cleanly"),
    );
    assert!(
        sole_mut.contains("$b: [") && sole_mut.contains("$o: 0"),
        "expected boxed 1-element slot for sole-use closure: {sole_mut}"
    );

    let freeze_ref = jsast::expr_to_string(
        &cx.borrow_view_for(Some(ValueId(4)), &Root::Value(ValueId(3)), &[], false)
            .expect("multi-use shared Freeze closure must box cleanly"),
    );
    assert!(
        freeze_ref.contains("$b: [") && freeze_ref.contains("$o: 0"),
        "expected boxed 1-element slot for shared Freeze closure: {freeze_ref}"
    );

    let aliased_mut = cx.borrow_view_for(Some(ValueId(8)), &Root::Value(ValueId(7)), &[], true);
    assert!(
        aliased_mut.is_err(),
        "aliased &mut on direct value with downstream read must fail closed, got: {:?}",
        aliased_mut.map(|e| jsast::expr_to_string(&e))
    );
}
