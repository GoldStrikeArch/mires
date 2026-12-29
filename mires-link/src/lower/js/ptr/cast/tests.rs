use std::num::NonZeroU64;

use mires_jir_ssa::repr::{
    Carrier, Func, Op, OpKind, Proj, RBlock, RCallee, RTerm, Root, ValueDef, ValueId,
};
use mires_object::index_vec::IndexVec;
use mires_object::item::{ItemSummary, JsName};
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AbiSignature, BinaryOp, CallSemantic, CastKind, ConstTree, DefinitionId, DirectItemRef, ItemId,
    Signature,
};
use mires_object::jir::types::{
    EnumTagLayout, FieldDescriptor, FieldKey, IntWidth, JsFacts, LayoutFacts, PointerForm, SigAbi,
    SigDescriptor, TransparentField, TypeDescriptor, TypeId, TypeKind, VariantDescriptor,
    WireEnumRepr,
};

use super::super::use_index::FieldRawViewMode;
use super::compute_erased_cast_facts;
use crate::lower::js::JsCx;

fn test_item(hash: u64) -> ItemId {
    ItemId {
        definition: DefinitionId {
            crate_id: 77,
            local_hash: hash,
        },
        instantiation: 1,
    }
}

fn vdef(ty: TypeId) -> ValueDef {
    ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    }
}

fn mk_plain_desc(
    id: TypeId,
    kind: TypeKind,
    size: u64,
    is_indirect: bool,
    pointer_form: Option<PointerForm>,
    fields: Vec<FieldDescriptor>,
) -> TypeDescriptor {
    let layout = if size == 0 {
        LayoutFacts::zst()
    } else {
        LayoutFacts::sized(size, NonZeroU64::new(size.min(8)).expect("non-zero align"))
    };
    let shape = if let Some(pf) = pointer_form {
        mires_object::jir::types::JsShape::Pointer(pf)
    } else if !fields.is_empty() && !matches!(kind, TypeKind::Adt { .. }) {
        mires_object::jir::types::JsShape::PositionalFields(
            mires_object::index_vec::IndexVec::from(fields),
        )
    } else {
        mires_object::jir::types::JsShape::Plain
    };
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout,
        js: JsFacts {
            is_indirect,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape,
            is_freeze: false,
        },
    }
}

struct PerCalleeFixture {
    interns: Interns,
    t_u64: TypeId,
    t_usize: TypeId,
    t_unit: TypeId,
    t_loc: TypeId,
    t_ref_u64: TypeId,
    t_ref_loc: TypeId,
    t_ref_span: TypeId,
    t_ptr_u64: TypeId,
    t_ptr_loc: TypeId,
    t_ptr_unit: TypeId,
    t_nonnull_unit: TypeId,
    t_fn_ref_u64: TypeId,
    t_fn_ref_loc: TypeId,
    t_fn_erased: TypeId,
    t_fndef_u64: TypeId,
    t_fndef_loc: TypeId,
    t_fndef_bad: TypeId,
    t_fndef_loc_bad: TypeId,
    t_carrier: TypeId,
    t_ref_carrier: TypeId,
    item_fmt_u64: ItemId,
    item_fmt_loc: ItemId,
    item_fmt_bad: ItemId,
    item_fmt_loc_bad: ItemId,
}

fn register_per_callee_base_types(interns: &mut Interns) {
    let f_line = interns.intern_str("line");
    let f_col = interns.intern_str("col");
    let f_start = interns.intern_str("start");
    let f_end = interns.intern_str("end");
    let f_ptr = interns.intern_str("pointer");
    let s_loc = interns.intern_str("Loc");
    let s_span = interns.intern_str("Span");
    let s_nonnull = interns.intern_str("NonNullUnit");

    let t_u64 = TypeId(1);
    let t_usize = TypeId(2);
    let t_unit = TypeId(3);
    let t_loc = TypeId(4);
    let t_span = TypeId(5);
    let t_ref_u64 = TypeId(6);
    let t_ref_loc = TypeId(7);
    let t_ref_span = TypeId(8);
    let t_ptr_u64 = TypeId(9);
    let t_ptr_loc = TypeId(10);
    let t_ptr_unit = TypeId(11);
    let t_nonnull_unit = TypeId(12);
    let t_carrier = TypeId(20);
    let t_ref_carrier = TypeId(21);

    interns.intern_type(mk_plain_desc(
        t_u64,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        8,
        false,
        None,
        Vec::new(),
    ));
    interns.intern_type(mk_plain_desc(
        t_usize,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
        None,
        Vec::new(),
    ));
    interns.intern_type(mk_plain_desc(
        t_unit,
        TypeKind::Tuple(Vec::new()),
        0,
        false,
        None,
        Vec::new(),
    ));
    let loc_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(f_line),
            ty: t_u64,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(f_col),
            ty: t_u64,
            offset: 8,
        },
    ];
    interns.intern_type(mk_plain_desc(
        t_loc,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 77,
                local_hash: 4,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_loc,
                fields: mires_object::index_vec::IndexVec::from(loc_fields.clone()),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        16,
        true,
        None,
        loc_fields,
    ));
    let span_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(f_start),
            ty: t_loc,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(f_end),
            ty: t_loc,
            offset: 16,
        },
    ];
    interns.intern_type(mk_plain_desc(
        t_span,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 77,
                local_hash: 5,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_span,
                fields: mires_object::index_vec::IndexVec::from(span_fields.clone()),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        32,
        true,
        None,
        span_fields,
    ));
    for (id, pt, form) in [
        (t_ref_u64, t_u64, PointerForm::Slot),
        (t_ref_loc, t_loc, PointerForm::Thin),
        (t_ref_span, t_span, PointerForm::Thin),
        (t_ref_carrier, t_carrier, PointerForm::Thin),
    ] {
        interns.intern_type(mk_plain_desc(
            id,
            TypeKind::Reference {
                pointee: pt,
                mutable: false,
            },
            4,
            false,
            Some(form),
            Vec::new(),
        ));
    }
    for (id, pt) in [(t_ptr_u64, t_u64), (t_ptr_loc, t_loc), (t_ptr_unit, t_unit)] {
        interns.intern_type(mk_plain_desc(
            id,
            TypeKind::RawPointer {
                pointee: pt,
                mutable: false,
            },
            4,
            false,
            Some(PointerForm::Slot),
            Vec::new(),
        ));
    }
    let nn_field = FieldDescriptor {
        key: FieldKey::Name(f_ptr),
        ty: t_ptr_unit,
        offset: 0,
    };
    interns.intern_type(TypeDescriptor {
        id: t_nonnull_unit,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 77,
                local_hash: 12,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_nonnull,
                fields: mires_object::index_vec::IndexVec::from(vec![nn_field]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero align")),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: Some(TransparentField {
                field: mires_object::jir::types::FieldIdx(0),
                ty: t_ptr_unit,
            }),
            peeled: t_ptr_unit,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
}

fn build_per_callee_fixture() -> PerCalleeFixture {
    let mut interns = Interns::new();
    register_per_callee_base_types(&mut interns);
    let f_val = interns.intern_str("value");
    let f_cb = interns.intern_str("formatter");
    let v_placeholder = interns.intern_str("Placeholder");
    let v_empty = interns.intern_str("Empty");
    let sym_u64 = interns.intern_str("fmt_u64");
    let sym_loc = interns.intern_str("fmt_loc");
    let sym_bad = interns.intern_str("fmt_bad");
    let sym_loc_bad = interns.intern_str("fmt_loc_bad");

    let t_u64 = TypeId(1);
    let t_usize = TypeId(2);
    let t_unit = TypeId(3);
    let t_loc = TypeId(4);
    let t_ref_u64 = TypeId(6);
    let t_ref_loc = TypeId(7);
    let t_ref_span = TypeId(8);
    let t_ptr_u64 = TypeId(9);
    let t_ptr_loc = TypeId(10);
    let t_ptr_unit = TypeId(11);
    let t_nonnull_unit = TypeId(12);
    let t_fn_ref_u64 = TypeId(13);
    let t_fn_ref_loc = TypeId(14);
    let t_fn_erased = TypeId(15);
    let t_fndef_u64 = TypeId(16);
    let t_fndef_loc = TypeId(17);
    let t_fndef_bad = TypeId(18);
    let t_fndef_loc_bad = TypeId(19);
    let t_carrier = TypeId(20);
    let t_ref_carrier = TypeId(21);

    let item_fmt_u64 = test_item(101);
    let item_fmt_loc = test_item(102);
    let item_fmt_bad = test_item(103);
    let item_fmt_loc_bad = test_item(104);

    let sig_u64 = interns.intern_sig(SigDescriptor {
        inputs: vec![t_ref_u64],
        output: t_u64,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    let sig_loc = interns.intern_sig(SigDescriptor {
        inputs: vec![t_ref_loc],
        output: t_u64,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    let sig_erased = interns.intern_sig(SigDescriptor {
        inputs: vec![t_nonnull_unit],
        output: t_u64,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    interns.intern_type(mk_plain_desc(
        t_fn_ref_u64,
        TypeKind::FnPtr { sig: sig_u64 },
        4,
        false,
        None,
        Vec::new(),
    ));
    interns.intern_type(mk_plain_desc(
        t_fn_ref_loc,
        TypeKind::FnPtr { sig: sig_loc },
        4,
        false,
        None,
        Vec::new(),
    ));
    interns.intern_type(mk_plain_desc(
        t_fn_erased,
        TypeKind::FnPtr { sig: sig_erased },
        4,
        false,
        None,
        Vec::new(),
    ));
    for (tid, item, sig, link_name) in [
        (t_fndef_u64, item_fmt_u64, sig_u64, sym_u64),
        (t_fndef_loc, item_fmt_loc, sig_loc, sym_loc),
        (t_fndef_bad, item_fmt_bad, sig_u64, sym_bad),
        (t_fndef_loc_bad, item_fmt_loc_bad, sig_loc, sym_loc_bad),
    ] {
        interns.intern_type(mk_plain_desc(
            tid,
            TypeKind::FnDef {
                def: item.definition,
                sig,
                instance: Some(DirectItemRef { item, link_name }),
            },
            0,
            false,
            None,
            Vec::new(),
        ));
    }

    let placeholder_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(f_val),
            ty: t_nonnull_unit,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(f_cb),
            ty: t_fn_erased,
            offset: 4,
        },
    ];
    interns.intern_type(TypeDescriptor {
        id: t_carrier,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 77,
                local_hash: 20,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    VariantDescriptor {
                        name: v_placeholder,
                        logical_discr: 0,
                        fields: mires_object::index_vec::IndexVec::from(placeholder_fields),
                    },
                    VariantDescriptor {
                        name: v_empty,
                        logical_discr: 1,
                        fields: mires_object::index_vec::IndexVec::new(),
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, NonZeroU64::new(4).expect("non-zero align")),
        js: JsFacts {
            is_indirect: true,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_carrier,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            is_freeze: false,
        },
    });

    PerCalleeFixture {
        interns,
        t_u64,
        t_usize,
        t_unit,
        t_loc,
        t_ref_u64,
        t_ref_loc,
        t_ref_span,
        t_ptr_u64,
        t_ptr_loc,
        t_ptr_unit,
        t_nonnull_unit,
        t_fn_ref_u64,
        t_fn_ref_loc,
        t_fn_erased,
        t_fndef_u64,
        t_fndef_loc,
        t_fndef_bad,
        t_fndef_loc_bad,
        t_carrier,
        t_ref_carrier,
        item_fmt_u64,
        item_fmt_loc,
        item_fmt_bad,
        item_fmt_loc_bad,
    }
}

fn mk_field_producer(
    item: ItemId,
    arg_ref_ty: TypeId,
    field_ty: TypeId,
    field_ptr_ty: TypeId,
    fndef_ty: TypeId,
    fn_ref_ty: TypeId,
    fx: &PerCalleeFixture,
) -> Func {
    Func {
        item,
        sig: Signature {
            arguments: vec![arg_ref_ty],
            result: fx.t_carrier,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(arg_ref_ty),
            vdef(field_ptr_ty),
            vdef(fx.t_ptr_unit),
            vdef(fx.t_nonnull_unit),
            vdef(fndef_ty),
            vdef(fn_ref_ty),
            vdef(fx.t_fn_erased),
            vdef(fx.t_carrier),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: field_ty,
                            },
                        ],
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: field_ptr_ty,
                        to: fx.t_ptr_unit,
                    },
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Aggregate {
                        ty: fx.t_nonnull_unit,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(2)],
                    },
                ),
                Op::value(ValueId(4), OriginId(0), OpKind::Const(ConstTree::Unit)),
                Op::value(
                    ValueId(5),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(4),
                        from: fndef_ty,
                        to: fn_ref_ty,
                    },
                ),
                Op::value(
                    ValueId(6),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(5),
                        from: fn_ref_ty,
                        to: fx.t_fn_erased,
                    },
                ),
                Op::value(
                    ValueId(7),
                    OriginId(0),
                    OpKind::Aggregate {
                        ty: fx.t_carrier,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(3), ValueId(6)],
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(7))),
        }]),
    }
}

fn mk_nested_loc_formatter(item: ItemId, inner_fndef_ty: TypeId, fx: &PerCalleeFixture) -> Func {
    Func {
        item,
        sig: Signature {
            arguments: vec![fx.t_ref_loc],
            result: fx.t_u64,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(fx.t_ref_loc),
            vdef(fx.t_ref_u64),
            vdef(fx.t_u64),
            vdef(fx.t_ptr_u64),
            vdef(fx.t_ptr_unit),
            vdef(fx.t_nonnull_unit),
            vdef(inner_fndef_ty),
            vdef(fx.t_fn_ref_u64),
            vdef(fx.t_fn_erased),
            vdef(fx.t_carrier),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: fx.t_u64,
                            },
                        ],
                        mutable: false,
                    },
                ),
                Op::value(ValueId(2), OriginId(0), OpKind::Deref(ValueId(1))),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: fx.t_u64,
                            },
                        ],
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(4),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(3),
                        from: fx.t_ptr_u64,
                        to: fx.t_ptr_unit,
                    },
                ),
                Op::value(
                    ValueId(5),
                    OriginId(0),
                    OpKind::Aggregate {
                        ty: fx.t_nonnull_unit,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(4)],
                    },
                ),
                Op::value(ValueId(6), OriginId(0), OpKind::Const(ConstTree::Unit)),
                Op::value(
                    ValueId(7),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(6),
                        from: inner_fndef_ty,
                        to: fx.t_fn_ref_u64,
                    },
                ),
                Op::value(
                    ValueId(8),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(7),
                        from: fx.t_fn_ref_u64,
                        to: fx.t_fn_erased,
                    },
                ),
                Op::value(
                    ValueId(9),
                    OriginId(0),
                    OpKind::Aggregate {
                        ty: fx.t_carrier,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(5), ValueId(8)],
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    }
}

fn mk_arith_formatter(fx: &PerCalleeFixture) -> Func {
    Func {
        item: fx.item_fmt_bad,
        sig: Signature {
            arguments: vec![fx.t_ref_u64],
            result: fx.t_u64,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(fx.t_ref_u64),
            vdef(fx.t_ptr_u64),
            vdef(fx.t_usize),
            vdef(fx.t_ptr_u64),
            vdef(fx.t_u64),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(1),
                        r: ValueId(2),
                        ty: fx.t_ptr_u64,
                    },
                ),
                Op::value(ValueId(4), OriginId(0), OpKind::Deref(ValueId(3))),
            ],
            term: RTerm::Return(Some(ValueId(4))),
        }]),
    }
}

fn mk_carrier_dispatcher(fx: &PerCalleeFixture) -> Func {
    Func {
        item: test_item(214),
        sig: Signature {
            arguments: vec![fx.t_ref_carrier],
            result: fx.t_u64,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(fx.t_ref_carrier),
            vdef(fx.t_carrier),
            vdef(fx.t_nonnull_unit),
            vdef(fx.t_carrier),
            vdef(fx.t_fn_erased),
            vdef(fx.t_u64),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(ValueId(1), OriginId(0), OpKind::Deref(ValueId(0))),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Field {
                        base: ValueId(1),
                        variant: Some(0),
                        field: 0,
                    },
                ),
                Op::value(ValueId(3), OriginId(0), OpKind::Deref(ValueId(0))),
                Op::value(
                    ValueId(4),
                    OriginId(0),
                    OpKind::Field {
                        base: ValueId(3),
                        variant: Some(0),
                        field: 1,
                    },
                ),
                Op::value(
                    ValueId(5),
                    OriginId(0),
                    OpKind::Call {
                        callee: RCallee::Indirect {
                            function: ValueId(4),
                            signature: fx.t_fn_erased,
                        },
                        args: vec![ValueId(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(5))),
        }]),
    }
}

#[test]
fn per_callee_erased_adt_safety_isolates_safe_and_nested_formatters_from_unsafe_siblings() {
    let fx = build_per_callee_fixture();

    let f_dangling = Func {
        item: test_item(201),
        sig: Signature {
            arguments: vec![fx.t_ptr_unit],
            result: fx.t_usize,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(fx.t_ptr_unit), vdef(fx.t_usize)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![Op::value(
                ValueId(1),
                OriginId(0),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(0),
                    from: fx.t_ptr_unit,
                    to: fx.t_usize,
                },
            )],
            term: RTerm::Return(Some(ValueId(1))),
        }]),
    };
    let f_fmt_u64 = Func {
        item: fx.item_fmt_u64,
        sig: Signature {
            arguments: vec![fx.t_ref_u64],
            result: fx.t_u64,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(fx.t_ref_u64), vdef(fx.t_u64)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![Op::value(
                ValueId(1),
                OriginId(0),
                OpKind::Deref(ValueId(0)),
            )],
            term: RTerm::Return(Some(ValueId(1))),
        }]),
    };
    let f_fmt_bad = mk_arith_formatter(&fx);
    let f_fmt_loc = mk_nested_loc_formatter(fx.item_fmt_loc, fx.t_fndef_u64, &fx);
    let f_fmt_loc_bad = mk_nested_loc_formatter(fx.item_fmt_loc_bad, fx.t_fndef_bad, &fx);

    let f_prod_u64 = mk_field_producer(
        test_item(210),
        fx.t_ref_loc,
        fx.t_u64,
        fx.t_ptr_u64,
        fx.t_fndef_u64,
        fx.t_fn_ref_u64,
        &fx,
    );
    let f_prod_loc = mk_field_producer(
        test_item(211),
        fx.t_ref_span,
        fx.t_loc,
        fx.t_ptr_loc,
        fx.t_fndef_loc,
        fx.t_fn_ref_loc,
        &fx,
    );
    let f_prod_bad = mk_field_producer(
        test_item(212),
        fx.t_ref_loc,
        fx.t_u64,
        fx.t_ptr_u64,
        fx.t_fndef_bad,
        fx.t_fn_ref_u64,
        &fx,
    );
    let f_prod_loc_bad = mk_field_producer(
        test_item(213),
        fx.t_ref_span,
        fx.t_loc,
        fx.t_ptr_loc,
        fx.t_fndef_loc_bad,
        fx.t_fn_ref_loc,
        &fx,
    );
    let f_dispatch = mk_carrier_dispatcher(&fx);

    let program = [
        (&f_dangling, &fx.interns),
        (&f_fmt_u64, &fx.interns),
        (&f_fmt_bad, &fx.interns),
        (&f_fmt_loc, &fx.interns),
        (&f_fmt_loc_bad, &fx.interns),
        (&f_prod_u64, &fx.interns),
        (&f_prod_loc, &fx.interns),
        (&f_prod_bad, &fx.interns),
        (&f_prod_loc_bad, &fx.interns),
        (&f_dispatch, &fx.interns),
    ];
    let key = (fx.t_carrier, 0, 0);
    let facts = compute_erased_cast_facts(&program, true);
    assert!(facts.non_arith_zst_erasers.is_empty());
    assert!(
        facts.safe_erased_adt_fields.is_empty(),
        "whole-field safety must fail closed when any callee is unsafe: {facts:?}"
    );
    assert!(facts
        .safe_erased_adt_callees
        .contains(&(key, fx.item_fmt_u64)));
    assert!(facts
        .safe_erased_adt_callees
        .contains(&(key, fx.item_fmt_loc)));
    assert!(!facts
        .safe_erased_adt_callees
        .contains(&(key, fx.item_fmt_bad)));
    assert!(
        !facts
            .safe_erased_adt_callees
            .contains(&(key, fx.item_fmt_loc_bad)),
        "nested formatter erasing into an unsafe callee must fail closed: {facts:?}"
    );
    assert_eq!(facts.adt_key_fn_fidx.get(&key), Some(&1));
    assert!(!facts.is_safe_adt_field_for_callee(key, None));
    assert!(facts.is_safe_adt_field_for_callee(key, Some(fx.item_fmt_u64)));
    assert!(facts.is_safe_adt_field_for_callee(key, Some(fx.item_fmt_loc)));
    assert!(!facts.is_safe_adt_field_for_callee(key, Some(fx.item_fmt_bad)));

    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let summary = ItemSummary::synthetic_available(JsName::from("per_callee_test"), None);
    let mode_for = |func: &Func| {
        let plan = crate::lower::fuse::plan_raw(func, None, &fx.interns.types, &fx.interns, &opts);
        let _plans_1 = crate::lower::WholeProgramPlans {
            erased_cast_info: (Some(&facts)).map_or(
                crate::lower::js::ErasedCastInfo::Conservative,
                crate::lower::js::ErasedCastInfo::Facts,
            ),
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            func,
            &plan,
            &fx.interns.types,
            &fx.interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_1,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        cx.field_raw_view_mode(ValueId(1))
    };
    assert_eq!(
        mode_for(&f_prod_u64),
        FieldRawViewMode::SingleElementOnly {
            elide_field_ptr: false,
        }
    );
    assert_eq!(
        mode_for(&f_prod_loc),
        FieldRawViewMode::SingleElementOnly {
            elide_field_ptr: false,
        }
    );
    assert_eq!(mode_for(&f_prod_bad), FieldRawViewMode::General);
    assert_eq!(mode_for(&f_prod_loc_bad), FieldRawViewMode::General);

    // Stage-2 violation (`SetField` mutating `formatter`) must disqualify EVERY per-callee entry.
    let f_set_field = Func {
        item: test_item(299),
        sig: Signature {
            arguments: vec![fx.t_carrier, fx.t_fn_erased],
            result: fx.t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(fx.t_carrier), vdef(fx.t_fn_erased)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![Op::effect(
                OriginId(0),
                OpKind::SetField {
                    base: ValueId(0),
                    variant: Some(0),
                    field: 1,
                    v: ValueId(1),
                },
            )],
            term: RTerm::Return(None),
        }]),
    };
    let mut stage2_bad_prog = program.to_vec();
    stage2_bad_prog.push((&f_set_field, &fx.interns));
    let stage2_bad = compute_erased_cast_facts(&stage2_bad_prog, true);
    assert!(stage2_bad.safe_erased_adt_fields.is_empty());
    assert!(stage2_bad.safe_erased_adt_callees.is_empty());
    assert!(stage2_bad.adt_key_fn_fidx.is_empty());
}

#[test]
fn host_boundary_handles_and_wrappers_are_never_classified_as_numeric_scalar_byte_views() {
    use mires_object::jir::types::{
        AdtKind, FieldIdx, IntFacts, JsShape, NominalAbi, PinnedBoundary, StructMeta,
        TransparentField,
    };

    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let host_ty = TypeId(2);
    let wrap_ty = TypeId(3);
    let u8_ty = TypeId(4);
    let ptr_host_ty = TypeId(5);
    let ptr_u8_ty = TypeId(6);

    let host_name = interns.intern_str("JsValue");
    let wrap_name = interns.intern_str("MaybeUninit");
    let field_name = interns.intern_str("handle");

    interns.types.insert(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(u32_ty)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: host_ty,
        name: Some(host_name),
        kind: TypeKind::Adt {
            def: test_item(901).definition,
            args: Vec::new(),
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: host_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            peeled: u32_ty,
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: u32_ty,
            }),
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(host_ty)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: wrap_ty,
        name: Some(wrap_name),
        kind: TypeKind::Adt {
            def: test_item(902).definition,
            args: vec![host_ty],
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: wrap_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(field_name),
                    ty: host_ty,
                    offset: 0,
                }]),
                opaque: false,
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            peeled: u32_ty,
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: host_ty,
            }),
            crosses_transparent_union: true,
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(wrap_ty)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: u8_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W8,
            }),
            ..JsFacts::plain(u8_ty)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: ptr_host_ty,
        name: None,
        kind: TypeKind::RawPointer {
            mutable: false,
            pointee: host_ty,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(ptr_host_ty)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: ptr_u8_ty,
        name: None,
        kind: TypeKind::RawPointer {
            mutable: false,
            pointee: u8_ty,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(ptr_u8_ty)
        },
    });

    assert!(!crate::lower::js::value::is_host_boundary(
        &interns.types,
        u32_ty
    ));
    assert!(crate::lower::js::value::is_host_boundary(
        &interns.types,
        host_ty
    ));
    assert!(crate::lower::js::value::is_host_boundary(
        &interns.types,
        wrap_ty
    ));

    let func = Func {
        item: test_item(903),
        sig: Signature {
            arguments: vec![ptr_host_ty],
            result: ptr_u8_ty,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(ptr_host_ty), vdef(ptr_u8_ty)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![Op::value(
                ValueId(1),
                OriginId(0),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: ptr_host_ty,
                    to: ptr_u8_ty,
                },
            )],
            term: RTerm::Return(Some(ValueId(1))),
        }]),
    };
    let opts = crate::opts::Opts::default();
    let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("host_boundary_test"), None);
    let mut cx = JsCx::for_test(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig::default(),
    );
    assert!(cx.scalar_view_kind(u32_ty).is_some());
    assert!(
        cx.scalar_view_kind(host_ty).is_none(),
        "JsValue (PinnedBoundary::Host) must never use scale_scalar"
    );
    assert!(
        cx.scalar_view_kind(wrap_ty).is_none(),
        "MaybeUninit<JsValue> must never use scale_scalar"
    );
    let cast_expr = cx
        .cast_pointer(host_ty, u8_ty, mires_jsast::jsast::id("p"))
        .expect("cast *const JsValue -> *const u8 must succeed");
    let cast_js = mires_jsast::jsast::expr_to_string(&cast_expr);
    assert!(
        !cast_js.contains("scale_scalar"),
        "cast *const JsValue -> *const u8 must NOT emit scale_scalar: {cast_js}"
    );
}
