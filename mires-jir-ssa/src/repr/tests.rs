use super::*;
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::StrId;
use mires_object::jir::origin::CallerLocation;
use mires_object::jir::semantic::{
    AbiSignature, BinaryOp, CallSemantic, ConstTree, DefinitionId, DropGlue, HostPayload,
};
use mires_object::jir::types::{
    AdtKind, EnumMeta, IntWidth, JsShape, NominalAbi, PinnedBoundary, SigAbi, StructMeta, TypeKind,
};
use mires_object::jir::verify::VerifyErrorKind;

#[test]
fn repr_mut_visitors_and_func_helpers() {
    let sig = Signature {
        arguments: Vec::new(),
        result: TypeId(1),
        abi: AbiSignature::default(),
    };
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 1,
        },
        instantiation: 1,
    };
    let mut builder = FuncBuilder::new(item, sig);
    let c0 = builder.cell(TypeId(2), false, OriginId(0));
    let mut func = builder.finish();
    let v0 = func.push_value(TypeId(1), Carrier::Baseline, OriginId(0));
    let v1 = func.push_value(TypeId(1), Carrier::Baseline, OriginId(0));
    assert_eq!(func.root_ty(Root::Value(v0)), Some(TypeId(1)));
    assert_eq!(func.root_ty(Root::Cell(c0)), Some(TypeId(2)));

    let mut op = OpKind::BorrowView {
        root: Root::Cell(c0),
        path: vec![Proj::Index(v0)],
        mutable: false,
    };
    let mut seen = Vec::new();
    op.for_each_use(|v| seen.push(v));
    assert_eq!(seen, vec![v0]);
    op.visit_values_mut(|v| *v = v1);
    op.visit_cells_mut(|c| *c = CellId(3));
    assert_eq!(
        op,
        OpKind::BorrowView {
            root: Root::Cell(CellId(3)),
            path: vec![Proj::Index(v1)],
            mutable: false,
        }
    );

    let mut term = RTerm::Switch {
        scrut: v0,
        scrut_ty: TypeId(1),
        cases: vec![SwitchCase::new(0, BlockTarget::new(RBlockId(1), vec![v0]))],
        default: BlockTarget::new(RBlockId(2), vec![v1]),
    };
    term.visit_values_mut(|v| {
        if *v == v0 {
            *v = v1;
        }
    });
    term.targets_mut(|b| b.0 += 10);
    assert_eq!(term.uses(), vec![v1, v1, v1]);
    assert_eq!(term.successors(), vec![RBlockId(11), RBlockId(12)]);
}

fn dummy_op(result: Option<ValueId>, kind: OpKind) -> Op {
    Op {
        result,
        origin: OriginId(0),
        kind,
    }
}

fn invoke_term(op: InvokeOp) -> RTerm {
    RTerm::Invoke {
        op: Box::new(op),
        normal: BlockTarget::bare(RBlockId(1)),
        unwind: BlockTarget::bare(RBlockId(2)),
    }
}

#[test]
fn rblock_all_ops_and_invoke_op_preserve_separation() {
    let op0 = dummy_op(Some(ValueId(0)), OpKind::Const(ConstTree::Unit));
    let op1 = dummy_op(Some(ValueId(1)), OpKind::Copy(ValueId(0)));
    let protected_call = InvokeOp::call_like(
        Some(ValueId(2)),
        OriginId(0),
        CallLikeThrowingOpKind::Call {
            callee: RCallee::Nop,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
    );
    let protected_op = protected_call.as_op().clone();

    let mut plain = RBlock {
        params: Vec::new(),
        plain_ops: vec![op0.clone()],
        term: RTerm::Return(None),
    };
    assert_eq!(plain.invoke_op(), None);
    assert_eq!(plain.op_count(), 1);
    assert!(!plain.is_invoke_op(0));
    plain.plain_ops.push(op1.clone());
    assert_eq!(
        plain.all_ops().cloned().collect::<Vec<_>>(),
        vec![op0.clone(), op1.clone()]
    );

    // Invoke block keeps the protected op inside RTerm::Invoke so plain_ops mutation
    // can never displace or drop it.
    let mut invoke = RBlock {
        params: Vec::new(),
        plain_ops: vec![op0.clone()],
        term: invoke_term(protected_call.clone()),
    };
    assert_eq!(invoke.invoke_op(), Some(&protected_call));
    assert_eq!(invoke.op_count(), 2);
    assert_eq!(invoke.op(0), Some(&op0));
    assert_eq!(invoke.op(1), Some(&protected_op));
    assert!(!invoke.is_invoke_op(0));
    assert!(invoke.is_invoke_op(1));

    invoke.plain_ops.push(op1.clone());
    assert_eq!(invoke.op_count(), 3);
    assert_eq!(
        invoke.all_ops().cloned().collect::<Vec<_>>(),
        vec![op0.clone(), op1.clone(), protected_op.clone()]
    );
    assert_eq!(
        invoke.all_ops().rev().cloned().collect::<Vec<_>>(),
        vec![protected_op.clone(), op1, op0]
    );

    // Clearing plain_ops still leaves the protected invoke op intact.
    invoke.plain_ops.clear();
    assert_eq!(invoke.op_count(), 1);
    assert_eq!(invoke.op(0), Some(&protected_op));
    assert!(invoke.is_invoke_op(0));
}

#[test]
fn invoke_op_round_trips_all_throwing_variants_and_rejects_non_throwing() {
    use mires_object::jir::interns::BytesId;

    let non_throwing = Op::value(ValueId(0), OriginId(0), OpKind::Const(ConstTree::Unit));
    assert_eq!(
        InvokeOp::try_from_op(non_throwing.clone()),
        Err(non_throwing)
    );

    // `Drop` and `Assert` with `result: Some(_)` must be rejected by `InvokeOp::try_from_op`.
    let bad_drop = Op::value(
        ValueId(9),
        OriginId(0),
        OpKind::Drop {
            root: Root::Cell(CellId(0)),
            path: Vec::new(),
            glue: DropGlue::Dynamic,
        },
    );
    assert_eq!(InvokeOp::try_from_op(bad_drop.clone()), Err(bad_drop));

    let bad_assert = Op::value(
        ValueId(9),
        OriginId(0),
        OpKind::Assert {
            cond: ValueId(0),
            expected: true,
            msg: RAssertMessage::NullPointer,
            track_caller: CallerLocation::None,
        },
    );
    assert_eq!(InvokeOp::try_from_op(bad_assert.clone()), Err(bad_assert));

    let variants = vec![
        InvokeOp::call_like(
            Some(ValueId(3)),
            OriginId(1),
            CallLikeThrowingOpKind::Call {
                callee: RCallee::Indirect {
                    function: ValueId(0),
                    signature: TypeId(7),
                },
                args: vec![ValueId(1), ValueId(2)],
                track_caller: CallerLocation::Forward,
                semantic: CallSemantic::Ordinary,
            },
        ),
        InvokeOp::call_like(
            Some(ValueId(4)),
            OriginId(2),
            CallLikeThrowingOpKind::Intrinsic {
                name: StrId(9),
                types: vec![TypeId(1)],
                fallback: None,
                args: vec![ValueId(0)],
                track_caller: CallerLocation::None,
            },
        ),
        InvokeOp::call_like(
            Some(ValueId(5)),
            OriginId(3),
            CallLikeThrowingOpKind::Host {
                payload: HostPayload::Extern(BytesId(1)),
                args: vec![ValueId(1)],
            },
        ),
        InvokeOp::drop(
            OriginId(4),
            Root::Cell(CellId(2)),
            vec![Proj::Index(ValueId(0))],
            DropGlue::Dynamic,
        ),
        InvokeOp::assert(
            OriginId(5),
            ValueId(0),
            true,
            RAssertMessage::BoundsCheck {
                length: ValueId(1),
                index: ValueId(2),
            },
            CallerLocation::None,
        ),
    ];

    for invoke in variants {
        let plain: Op = invoke.clone().into_op();
        let promoted = InvokeOp::try_from_op(plain).expect("throwing op promotes");
        assert_eq!(promoted, invoke);
    }

    // `set_call_like_kind` preserves `result`, while `set_effect_kind` clears `result = None`.
    let mut mut_inv = InvokeOp::call_like(
        Some(ValueId(7)),
        OriginId(1),
        CallLikeThrowingOpKind::Call {
            callee: RCallee::Nop,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
    );
    mut_inv.set_call_like_kind(CallLikeThrowingOpKind::Host {
        payload: HostPayload::Extern(BytesId(2)),
        args: vec![ValueId(0)],
    });
    assert_eq!(mut_inv.result(), Some(ValueId(7)));
    assert!(mut_inv.call_like_result_mut().is_some());

    mut_inv.set_effect_kind(ThrowingOpKind::Assert {
        cond: ValueId(0),
        expected: true,
        msg: RAssertMessage::NullPointer,
        track_caller: CallerLocation::None,
    });
    assert_eq!(mut_inv.result(), None);
    assert!(mut_inv.call_like_result_mut().is_none());

    // `OpMut::set_call_like_kind` and `OpMut::set_effect_kind` maintain the same invariant.
    let mut plain_op = Op::value(ValueId(8), OriginId(0), OpKind::Const(ConstTree::Unit));
    OpMut::Plain(&mut plain_op).set_call_like_kind(CallLikeThrowingOpKind::Host {
        payload: HostPayload::Extern(BytesId(3)),
        args: Vec::new(),
    });
    assert_eq!(plain_op.result, Some(ValueId(8)));
    OpMut::Plain(&mut plain_op).set_effect_kind(ThrowingOpKind::Drop {
        root: Root::Cell(CellId(0)),
        path: Vec::new(),
        glue: DropGlue::Dynamic,
    });
    assert_eq!(plain_op.result, None);

    // `CallLikeThrowingOpKind` conversions and operand visitors.
    let mut call_like = CallLikeThrowingOpKind::Call {
        callee: RCallee::Indirect {
            function: ValueId(1),
            signature: TypeId(2),
        },
        args: vec![ValueId(3)],
        track_caller: CallerLocation::None,
        semantic: CallSemantic::Ordinary,
    };
    assert_eq!(call_like.uses(), vec![ValueId(1), ValueId(3)]);
    call_like.visit_values_mut(|v| v.0 += 10);
    assert_eq!(call_like.uses(), vec![ValueId(11), ValueId(13)]);
    let throwing: ThrowingOpKind = call_like.clone().into();
    assert_eq!(
        CallLikeThrowingOpKind::try_from(throwing),
        Ok(call_like.clone())
    );
    let op_kind: OpKind = call_like.clone().into();
    assert_eq!(CallLikeThrowingOpKind::try_from(op_kind), Ok(call_like));
    assert!(CallLikeThrowingOpKind::try_from(ThrowingOpKind::Drop {
        root: Root::Cell(CellId(0)),
        path: Vec::new(),
        glue: DropGlue::Dynamic,
    })
    .is_err());
    assert!(CallLikeThrowingOpKind::try_from(OpKind::Copy(ValueId(0))).is_err());
}

#[test]
fn carrier_policy_covers_every_carrier_variant() {
    let mut policy = CarrierPolicy::BASELINE;
    assert!(policy.allows(Carrier::Baseline));
    for &carrier in &Carrier::ALL[1..] {
        assert!(!policy.allows(carrier), "unexpectedly allowed {carrier:?}");
        policy = policy.with(carrier);
        assert!(policy.allows(carrier), "should allow {carrier:?}");
    }
}

fn test_type_table() -> TypeTable {
    use std::num::NonZeroU64;

    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, PointerForm, TypeDescriptor,
    };

    let make = |id: u128, kind: TypeKind, is_indirect: bool, shape: JsShape| TypeDescriptor {
        id: TypeId(id),
        name: None,
        kind,
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect,
            needs_clone: is_indirect,
            crosses_transparent_union: false,
            transparent: None,
            peeled: TypeId(id),
            byte_element: false,
            shape,
            is_freeze: false,
        },
    };

    let mut table = TypeTable::new();
    // 1: i32, 2: bool
    table.insert(make(
        1,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        false,
        JsShape::Int(IntFacts {
            signed: true,
            width: IntWidth::W32,
        }),
    ));
    table.insert(make(2, TypeKind::Bool, false, JsShape::Plain));
    // 3: struct Pair { a: i32, b: bool }
    let pair_fields = IndexVec::from(vec![
        FieldDescriptor {
            key: FieldKey::Name(StrId(0)),
            ty: TypeId(1),
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(StrId(1)),
            ty: TypeId(2),
            offset: 4,
        },
    ]);
    table.insert(make(
        3,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 10,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(2),
                fields: pair_fields,
                meta: StructMeta::default(),
            },
        },
        true,
        JsShape::Plain,
    ));
    // 4: [i32; 2] (only Index(0) in JsShape::PositionalFields, matching backend encoding)
    table.insert(make(
        4,
        TypeKind::Array {
            element: TypeId(1),
            length: 2,
        },
        true,
        JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
            key: FieldKey::Index(0),
            ty: TypeId(1),
            offset: 0,
        }])),
    ));
    // 5: &mut i32
    table.insert(make(
        5,
        TypeKind::Reference {
            pointee: TypeId(1),
            mutable: true,
        },
        false,
        JsShape::Pointer(PointerForm::Slot),
    ));
    // 6: TypeKind::Opaque
    table.insert(make(6, TypeKind::Opaque, false, JsShape::Plain));
    // 7: Adt { kind: AdtKind::Opaque }
    table.insert(make(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 11,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Opaque,
        },
        false,
        JsShape::Plain,
    ));
    table
}

fn verify_single_block_func(
    arg_tys: Vec<TypeId>,
    result_ty: TypeId,
    build: impl FnOnce(&mut FuncBuilder, &[ValueId]) -> ValueId,
) -> Func {
    let sig = Signature {
        arguments: arg_tys.clone(),
        result: result_ty,
        abi: AbiSignature {
            parameters: arg_tys.len() as u16,
            ..AbiSignature::default()
        },
    };
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 99,
        },
        instantiation: 0,
    };
    let mut builder = FuncBuilder::new(item, sig);
    let params: Vec<ValueId> = arg_tys
        .into_iter()
        .map(|ty| builder.param(ty, OriginId(0)))
        .collect();
    let ret = build(&mut builder, &params);
    builder.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ret)));
    builder.finish()
}

#[test]
fn verifier_rejects_invalid_field_and_deref_none_cases() {
    let table = test_type_table();
    const I32: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const PAIR: TypeId = TypeId(3);
    const ARR: TypeId = TypeId(4);
    const REF_I32: TypeId = TypeId(5);
    const OPAQUE: TypeId = TypeId(6);
    const OPAQUE_ADT: TypeId = TypeId(7);

    // Field on non-aggregate scalar must fail.
    let scalar_field = verify_single_block_func(vec![I32], I32, |b, p| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p[0],
                variant: None,
                field: 0,
            },
            I32,
            OriginId(0),
        )
    });
    assert!(scalar_field.verify(&table).is_err());

    // SetField on non-aggregate scalar must fail.
    let scalar_set_field = verify_single_block_func(vec![I32], I32, |b, p| {
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::SetField {
                base: p[0],
                variant: None,
                field: 0,
                v: p[0],
            },
            OriginId(0),
        );
        p[0]
    });
    assert!(scalar_set_field.verify(&table).is_err());

    // Out-of-range struct field must fail.
    let bad_pair_field = verify_single_block_func(vec![PAIR], I32, |b, p| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p[0],
                variant: None,
                field: 2,
            },
            I32,
            OriginId(0),
        )
    });
    assert!(bad_pair_field.verify(&table).is_err());

    // Array field < length verifies and checks element type; field >= length fails.
    let good_arr_field = verify_single_block_func(vec![ARR], I32, |b, p| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p[0],
                variant: None,
                field: 1,
            },
            I32,
            OriginId(0),
        )
    });
    good_arr_field
        .verify(&table)
        .expect("array element field 1 < length verifies");

    let bad_arr_ty = verify_single_block_func(vec![ARR], BOOL, |b, p| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p[0],
                variant: None,
                field: 1,
            },
            BOOL,
            OriginId(0),
        )
    });
    assert!(bad_arr_ty.verify(&table).is_err());

    let bad_arr_oob = verify_single_block_func(vec![ARR], I32, |b, p| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p[0],
                variant: None,
                field: 2,
            },
            I32,
            OriginId(0),
        )
    });
    assert!(bad_arr_oob.verify(&table).is_err());

    // Legitimately opaque types remain accepted for Field.
    for opaque_ty in [OPAQUE, OPAQUE_ADT] {
        let opaque_field = verify_single_block_func(vec![opaque_ty], I32, |b, p| {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: p[0],
                    variant: None,
                    field: 0,
                },
                I32,
                OriginId(0),
            )
        });
        opaque_field
            .verify(&table)
            .expect("opaque type field projection verifies");
    }

    // Deref / StoreThrough on non-pointer parameter must fail.
    let bad_deref = verify_single_block_func(vec![I32], I32, |b, p| {
        b.op(FuncBuilder::ENTRY, OpKind::Deref(p[0]), I32, OriginId(0))
    });
    assert!(bad_deref.verify(&table).is_err());

    let bad_store = verify_single_block_func(vec![I32], I32, |b, p| {
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: p[0], v: p[0] },
            OriginId(0),
        );
        p[0]
    });
    assert!(bad_store.verify(&table).is_err());

    // Real pointer Deref verifies matching pointee and rejects mismatched pointee.
    let good_deref = verify_single_block_func(vec![REF_I32], I32, |b, p| {
        b.op(FuncBuilder::ENTRY, OpKind::Deref(p[0]), I32, OriginId(0))
    });
    good_deref.verify(&table).expect("valid ref deref verifies");

    let wrong_deref_ty = verify_single_block_func(vec![REF_I32], BOOL, |b, p| {
        b.op(FuncBuilder::ENTRY, OpKind::Deref(p[0]), BOOL, OriginId(0))
    });
    assert!(wrong_deref_ty.verify(&table).is_err());

    // Synthetic BorrowView with a non-pointer placeholder type remains accepted for
    // Deref and StoreThrough.
    let synthetic_view = verify_single_block_func(vec![PAIR], I32, |b, p| {
        let view = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(p[0]),
                path: vec![Proj::Field { field: 0, ty: I32 }],
                mutable: true,
            },
            I32,
            OriginId(0),
        );
        let loaded = b.op(FuncBuilder::ENTRY, OpKind::Deref(view), I32, OriginId(0));
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough {
                ptr: view,
                v: loaded,
            },
            OriginId(0),
        );
        loaded
    });
    synthetic_view
        .verify(&table)
        .expect("synthetic BorrowView deref/store verifies");

    // Opaque pointer Deref remains accepted.
    let opaque_deref = verify_single_block_func(vec![OPAQUE], I32, |b, p| {
        b.op(FuncBuilder::ENTRY, OpKind::Deref(p[0]), I32, OriginId(0))
    });
    opaque_deref
        .verify(&table)
        .expect("opaque pointer deref verifies");
}

#[test]
fn dominators_exposes_deduped_preds_succs_and_guards_corrupt_idom() {
    let sig = Signature {
        arguments: vec![TypeId(1)],
        result: TypeId(1),
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 42,
        },
        instantiation: 0,
    };
    let mut b = FuncBuilder::new(item, sig);
    let p0 = b.param(TypeId(1), OriginId(0));
    let left = b.block();
    let right = b.block();
    let merge = b.block();
    let dead = b.block();

    // Duplicate edges to `left` in Switch must be deduplicated in `succs` and `preds`.
    b.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: p0,
            scrut_ty: TypeId(1),
            cases: vec![SwitchCase::bare(0, left), SwitchCase::bare(1, left)],
            default: BlockTarget::bare(right),
        },
    );
    b.terminate(left, RTerm::Goto(BlockTarget::bare(merge)));
    b.terminate(right, RTerm::Goto(BlockTarget::bare(merge)));
    b.terminate(merge, RTerm::Return(Some(p0)));
    b.terminate(dead, RTerm::Goto(BlockTarget::bare(dead)));

    let mut func = b.finish();
    // Exercise typed Func accessors.
    assert_eq!(func.value(p0).ty, TypeId(1));
    func.value_mut(p0).origin = OriginId(1);
    assert_eq!(func.value(p0).origin, OriginId(1));
    assert!(func.block(merge).plain_ops.is_empty());
    func.block_mut(merge).plain_ops.clear();
    let cell_id = func.cells.push(CellDef {
        ty: TypeId(1),
        boxed: false,
        preserve_identity: false,
        origin: OriginId(0),
    });
    assert!(!func.cell(cell_id).boxed);
    func.cell_mut(cell_id).boxed = true;
    assert!(func.cell(cell_id).boxed);

    let mut term_succs = Vec::new();
    func.block(FuncBuilder::ENTRY)
        .term
        .for_each_succ(|s| term_succs.push(s));
    assert_eq!(term_succs, vec![left, left, right]);

    let doms = Dominators::of(&func);
    assert_eq!(doms.succs[FuncBuilder::ENTRY], vec![left, right]);
    assert_eq!(doms.preds[left], vec![FuncBuilder::ENTRY]);
    assert_eq!(doms.preds[merge], vec![left, right]);
    assert_eq!(doms.succs[dead], vec![dead]);
    assert_eq!(doms.preds[dead], vec![dead]);
    assert_eq!(doms.idom[merge], Some(FuncBuilder::ENTRY));
    assert!(!doms.is_reachable(dead));
    assert!(doms.dominates(FuncBuilder::ENTRY, merge));
    assert!(!doms.dominates(left, merge));

    // Corrupt self-looping `idom` must terminate in `intersect` instead of spinning forever.
    let corrupt = [Some(0), Some(1), Some(2)];
    assert_eq!(Dominators::intersect(&corrupt, 1, 2), 0);
}

#[test]
fn verifier_handles_more_than_64_values_and_cells() {
    // Build a diamond CFG with >64 values and >64 cells, moving value 65 on one branch and
    // allocating cell 65 on only one branch.
    let table = test_type_table();
    const I32: TypeId = TypeId(1);
    let sig = Signature {
        arguments: vec![I32],
        result: I32,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 77,
        },
        instantiation: 0,
    };
    let mut builder = FuncBuilder::new(item, sig);
    let p0 = builder.param(I32, OriginId(0));
    let mut last_v = p0;
    let mut last_c = CellId(0);
    for _ in 0..70 {
        last_v = builder.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            I32,
            OriginId(0),
        );
        last_c = builder.cell(I32, false, OriginId(0));
    }
    let left = builder.block();
    let right = builder.block();
    let merge = builder.block();
    builder.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: p0,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, left)],
            default: BlockTarget::bare(right),
        },
    );
    // Move `last_v` only in `left`, and allocate `last_c` only in `left`.
    let _moved = builder.op(left, OpKind::Move(last_v), I32, OriginId(0));
    builder.effect(left, OpKind::CellAlloc(last_c), OriginId(0));
    builder.terminate(left, RTerm::Goto(BlockTarget::bare(merge)));
    builder.terminate(right, RTerm::Goto(BlockTarget::bare(merge)));
    builder.terminate(merge, RTerm::Return(Some(last_v)));

    let mut func = builder.finish();
    let err = func
        .verify(&table)
        .expect_err("use of v70 after move on left branch must fail");
    assert_eq!(err.kind, VerifyErrorKind::UseAfterMove);

    // Fix the move use, then load `last_c` in `merge`: must fail because `right` never
    // allocated `last_c`.
    let loaded = func.push_value(I32, Carrier::Baseline, OriginId(0));
    func.block_mut(merge).plain_ops.push(Op {
        result: Some(loaded),
        origin: OriginId(0),
        kind: OpKind::CellLoad(last_c),
    });
    func.block_mut(merge).term = RTerm::Return(Some(loaded));
    let err = func
        .verify(&table)
        .expect_err("load of cell 69 allocated on only one branch must fail");
    assert!(err.message.contains("before being allocated"), "{err}");

    // Allocating `last_c` on `right` too makes it verify cleanly.
    func.block_mut(right).plain_ops.push(Op {
        result: None,
        origin: OriginId(0),
        kind: OpKind::CellAlloc(last_c),
    });
    func.verify(&table)
        .expect("cell allocated on both branches verifies");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers Binary, Repeat, Discriminant, SliceView, Intrinsic, Spill, and Call verifier rejections"
)]
fn tightened_verify_checks_reject_invalid_ops_and_signatures() {
    use mires_object::jir::types::{
        EnumTagLayout, IntFacts, JsFacts, LayoutFacts, SigDescriptor, TypeDescriptor,
        VariantDescriptor,
    };

    const I32: TypeId = TypeId(10);
    const U32: TypeId = TypeId(11);
    const BOOL: TypeId = TypeId(12);
    const ARR4_I32: TypeId = TypeId(13);
    const ENUM_TY: TypeId = TypeId(14);
    const SLICE_I32: TypeId = TypeId(15);
    const REF_SLICE_I32: TypeId = TypeId(16);
    const REF_I32: TypeId = TypeId(17);
    const FN_PTR: TypeId = TypeId(18);
    const UNIT: TypeId = TypeId(19);

    let mut interns = Interns::new();
    let fn_sig = interns.intern_sig(SigDescriptor {
        inputs: vec![I32, U32],
        output: I32,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    let mk_js = |peeled, int: Option<IntFacts>| JsFacts {
        shape: int.map_or(JsShape::Plain, JsShape::Int),
        ..JsFacts::plain(peeled)
    };
    let insert = |interns: &mut Interns, id, kind, int| {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::unknown(true),
            js: mk_js(id, int),
        });
    };
    insert(
        &mut interns,
        I32,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        Some(IntFacts {
            signed: true,
            width: IntWidth::W32,
        }),
    );
    insert(
        &mut interns,
        U32,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        Some(IntFacts {
            signed: false,
            width: IntWidth::W32,
        }),
    );
    insert(&mut interns, BOOL, TypeKind::Bool, None);
    insert(
        &mut interns,
        ARR4_I32,
        TypeKind::Array {
            element: I32,
            length: 4,
        },
        None,
    );
    insert(
        &mut interns,
        ENUM_TY,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 14,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: StrId(0),
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: StrId(0),
                        fields: IndexVec::new(),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        None,
    );
    insert(&mut interns, SLICE_I32, TypeKind::Slice(I32), None);
    insert(
        &mut interns,
        REF_SLICE_I32,
        TypeKind::Reference {
            pointee: SLICE_I32,
            mutable: false,
        },
        None,
    );
    insert(
        &mut interns,
        REF_I32,
        TypeKind::Reference {
            pointee: I32,
            mutable: false,
        },
        None,
    );
    insert(&mut interns, FN_PTR, TypeKind::FnPtr { sig: fn_sig }, None);
    interns.intern_type(TypeDescriptor {
        id: UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: mk_js(UNIT, None),
    });

    let item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 99,
        },
        instantiation: 0,
    };
    let mk_sig = |arguments: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: arguments.len() as u16,
            ..AbiSignature::default()
        },
        arguments,
        result,
    };

    // 1. Binary right operand type mismatch rejected.
    {
        let mut b = FuncBuilder::new(item, mk_sig(vec![I32, U32], I32));
        let p0 = b.param(I32, OriginId(0));
        let p1 = b.param(U32, OriginId(0));
        let bad = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: p0,
                r: p1,
                ty: I32,
            },
            I32,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bad)));
        assert!(b.finish().verify(&interns.types).is_err());
    }

    // 2. Repeat count mismatch rejected.
    {
        let mut b = FuncBuilder::new(item, mk_sig(vec![I32], ARR4_I32));
        let p0 = b.param(I32, OriginId(0));
        let bad = b.op(
            FuncBuilder::ENTRY,
            OpKind::Repeat { v: p0, count: 5 },
            ARR4_I32,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bad)));
        assert!(b.finish().verify(&interns.types).is_err());
    }

    // 3. Discriminant on bare scalar is valid in Rust MIR (`core::mem::discriminant(&1i32)`),
    //    non-integer Discriminant result is rejected, and SetDiscriminant out-of-range is rejected.
    {
        let mut b = FuncBuilder::new(item, mk_sig(vec![I32], I32));
        let p0 = b.param(I32, OriginId(0));
        let ok = b.op(
            FuncBuilder::ENTRY,
            OpKind::Discriminant(p0),
            I32,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ok)));
        assert!(b.finish().verify(&interns.types).is_ok());
    }
    {
        let mut b = FuncBuilder::new(item, mk_sig(vec![I32], REF_I32));
        let p0 = b.param(I32, OriginId(0));
        let bad = b.op(
            FuncBuilder::ENTRY,
            OpKind::Discriminant(p0),
            REF_I32,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bad)));
        assert!(b.finish().verify(&interns.types).is_err());
    }
    {
        let mut b = FuncBuilder::new(item, mk_sig(vec![ENUM_TY], UNIT));
        let p0 = b.param(ENUM_TY, OriginId(0));
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::SetDiscriminant {
                base: p0,
                variant: 5,
            },
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        assert!(b.finish().verify(&interns.types).is_err());
    }

    // 4. SliceView with non-integer length rejected; valid SliceView accepted.
    {
        let mut b = FuncBuilder::new(item, mk_sig(vec![REF_I32, BOOL], REF_SLICE_I32));
        let ptr = b.param(REF_I32, OriginId(0));
        let len = b.param(BOOL, OriginId(0));
        let bad = b.op(
            FuncBuilder::ENTRY,
            OpKind::SliceView { ptr, len },
            REF_SLICE_I32,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bad)));
        assert!(b.finish().verify(&interns.types).is_err());
    }

    // 5. SpillSlot(NonZeroU32) rejects slot 0 at construction; SpillSlot(1) verifies cleanly.
    assert_eq!(SpillSlot::new(0), None);
    {
        let slot1 = SpillSlot::new(1).expect("slot 1 is non-zero");
        let mut b = FuncBuilder::new(item, mk_sig(vec![I32], I32));
        let p0 = b.param(I32, OriginId(0));
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::SpillWrite {
                index: slot1,
                v: p0,
            },
            OriginId(0),
        );
        let ok = b.op(
            FuncBuilder::ENTRY,
            OpKind::SpillRead(slot1),
            I32,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ok)));
        assert!(b.finish().verify(&interns.types).is_ok());
    }

    // 6. Indirect call argument count / type mismatch caught by `verify_with_interns`.
    {
        let mut b = FuncBuilder::new(item, mk_sig(vec![FN_PTR, I32], I32));
        let f = b.param(FN_PTR, OriginId(0));
        let x = b.param(I32, OriginId(0));
        let bad = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: f,
                    signature: FN_PTR,
                },
                args: vec![x], // signature expects (I32, U32)!
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bad)));
        assert!(b.finish().verify_with_interns(&interns).is_err());
    }
    {
        let mut b = FuncBuilder::new(item, mk_sig(vec![FN_PTR, I32, U32], I32));
        let f = b.param(FN_PTR, OriginId(0));
        let x = b.param(I32, OriginId(0));
        let y = b.param(U32, OriginId(0));
        let ok = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: f,
                    signature: FN_PTR,
                },
                args: vec![x, y],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ok)));
        assert!(b.finish().verify_with_interns(&interns).is_ok());
    }
}

#[test]
fn verified_func_enforces_verification_and_stage_transitions() {
    use mires_object::jir::semantic::InlineHint;
    use mires_object::jir::types::{IntFacts, JsFacts, LayoutFacts, TypeDescriptor};

    let mut interns = Interns::new();
    let i32_ty = TypeId(1);
    interns.intern_type(TypeDescriptor {
        id: i32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::unknown(true),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: true,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(i32_ty)
        },
    });
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 1,
        },
        instantiation: 0,
    };
    let sig = Signature {
        abi: AbiSignature {
            parameters: 0,
            spread: None,
            caller_location: false,
            inline: InlineHint::None,
        },
        arguments: Vec::new(),
        result: i32_ty,
    };

    // Invalid IR cannot enter `VerifiedFunc`.
    let mut bad = FuncBuilder::new(item, sig.clone());
    bad.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ValueId(99))));
    assert!(bad
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .is_err());

    // Valid IR enters `VerifiedFunc<PreAbi>`, supports `with_item`, `try_commit_carriers_with_interns`,
    // `try_pass_tracked_with_interns`, and advances to `VerifiedFunc<AbiRewritten>`.
    let mut good = FuncBuilder::new(item, sig);
    let c = good.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 7,
            width: IntWidth::W32,
        }),
        i32_ty,
        OriginId(0),
    );
    good.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
    let pre: VerifiedFunc<PreAbi> = good
        .finish()
        .into_verified_with_interns(&interns)
        .expect("valid func verifies");
    assert_eq!(pre.carrier_policy(), CarrierPolicy::BASELINE);
    let retagged = pre.with_item(ItemId {
        instantiation: 9,
        ..item
    });
    assert_eq!(retagged.item.instantiation, 9);
    assert_eq!(retagged.carrier_policy(), CarrierPolicy::BASELINE);

    let widened_policy = CarrierPolicy::BASELINE.with(Carrier::FmtKernel);
    let (retagged, out, dirty) = retagged
        .try_commit_carriers_with_interns(
            &interns,
            CarrierCommit::allowing(Carrier::FmtKernel),
            |func| {
                func.plain_ops_mut(RBlockId(0))[0].kind = OpKind::Const(ConstTree::Scalar {
                    bits: 42,
                    width: IntWidth::W32,
                });
                42u32
            },
        )
        .expect("valid rewrite re-verifies");
    assert!(dirty);
    assert_eq!(out, 42);
    assert_eq!(retagged.carrier_policy(), widened_policy);

    // An invalid rewrite fails re-verification.
    let invalid_rewrite = retagged
        .clone()
        .try_pass_tracked_with_interns(&interns, |func| {
            *func.term_mut(RBlockId(0)) = RTerm::Return(Some(ValueId(999)));
        });
    assert!(invalid_rewrite.is_err());

    // `try_rewrite_to_abi_with_interns` transitions `PreAbi -> AbiRewritten` with verification
    // under the existing `CarrierPolicy`, rejecting invalid rewrites.
    let invalid_abi = retagged
        .clone()
        .try_rewrite_to_abi_with_interns(&interns, |func| {
            func.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(999)));
        });
    assert!(invalid_abi.is_err());

    let (abi_mutated, tag) = retagged
        .clone()
        .try_rewrite_to_abi_with_interns(&interns, |func| {
            func.blocks[RBlockId(0)].plain_ops[0].kind = OpKind::Const(ConstTree::Scalar {
                bits: 99,
                width: IntWidth::W32,
            });
            "abi"
        })
        .expect("valid ABI rewrite verifies");
    assert_eq!(tag, "abi");
    assert_eq!(abi_mutated.carrier_policy(), widened_policy);
    assert_eq!(
        abi_mutated.blocks[RBlockId(0)].plain_ops[0].kind,
        OpKind::Const(ConstTree::Scalar {
            bits: 99,
            width: IntWidth::W32,
        })
    );

    let rewritten: VerifiedFunc<AbiRewritten> = retagged.into_abi_rewritten_unchanged();
    assert_eq!(rewritten.carrier_policy(), widened_policy);
    let erased: VerifiedFunc<AnyStage> = rewritten.erase_stage();
    assert_eq!(erased.carrier_policy(), widened_policy);
    assert_eq!(
        erased.blocks[RBlockId(0)].plain_ops[0].kind,
        OpKind::Const(ConstTree::Scalar {
            bits: 42,
            width: IntWidth::W32,
        })
    );
}

#[test]
fn verifier_fast_paths_preserve_all_edge_case_invariants() {
    let table = test_type_table();
    const I32: TypeId = TypeId(1);
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 202,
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

    // 1. 1-block self-loop: valid loop, use-after-move in terminator, and cell-before-alloc.
    {
        let mut b = FuncBuilder::new(item, mk_sig(vec![I32], I32));
        let p0 = b.param(I32, OriginId(0));
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Goto(BlockTarget::new(FuncBuilder::ENTRY, vec![p0])),
        );
        b.finish()
            .verify(&table)
            .expect("valid 1-block self-loop verifies");
    }
    {
        let mut b = FuncBuilder::new(item, mk_sig(vec![I32], I32));
        let p0 = b.param(I32, OriginId(0));
        let _m = b.op(FuncBuilder::ENTRY, OpKind::Move(p0), I32, OriginId(0));
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Goto(BlockTarget::new(FuncBuilder::ENTRY, vec![p0])),
        );
        let err = b
            .finish()
            .verify(&table)
            .expect_err("use of moved value on 1-block self-loop edge must fail");
        assert_eq!(err.kind, VerifyErrorKind::UseAfterMove);
    }
    {
        let mut b = FuncBuilder::new(item, mk_sig(vec![I32], I32));
        let p0 = b.param(I32, OriginId(0));
        let c0 = b.cell(I32, false, OriginId(0));
        let loaded = b.op(FuncBuilder::ENTRY, OpKind::CellLoad(c0), I32, OriginId(0));
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(c0), OriginId(0));
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Goto(BlockTarget::new(FuncBuilder::ENTRY, vec![loaded])),
        );
        let _ = p0;
        let err = b
            .finish()
            .verify(&table)
            .expect_err("cell load before alloc in 1-block self-loop must fail");
        assert!(err.message.contains("before being allocated"), "{err}");
    }

    // 2. Wide move dataflow (>64 distinct moved values across a diamond CFG).
    {
        let mut b = FuncBuilder::new(item, mk_sig(vec![I32], I32));
        let p0 = b.param(I32, OriginId(0));
        let mut vals = Vec::with_capacity(70);
        for _ in 0..70 {
            vals.push(b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                I32,
                OriginId(0),
            ));
        }
        let left = b.block();
        let right = b.block();
        let merge = b.block();
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: p0,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(0, left)],
                default: BlockTarget::bare(right),
            },
        );
        for &v in &vals {
            let _ = b.op(left, OpKind::Move(v), I32, OriginId(0));
        }
        b.terminate(left, RTerm::Goto(BlockTarget::bare(merge)));
        b.terminate(right, RTerm::Goto(BlockTarget::bare(merge)));
        b.terminate(merge, RTerm::Return(Some(vals[69])));
        let err = b
            .finish()
            .verify(&table)
            .expect_err("70th distinct moved value used in merge must fail");
        assert_eq!(err.kind, VerifyErrorKind::UseAfterMove);
    }

    // 3. Switch duplicate detection for sorted, unsorted valid, and unsorted duplicate cases.
    for (cases_vals, expect_ok) in [
        (vec![0u128, 1, 2], true),
        (vec![5u128, 1, 3], true),
        (vec![1u128, 1], false),
        (vec![5u128, 1, 5], false),
    ] {
        let mut b = FuncBuilder::new(item, mk_sig(vec![I32], I32));
        let p0 = b.param(I32, OriginId(0));
        let arm = b.block();
        let cases = cases_vals
            .into_iter()
            .map(|v| SwitchCase::bare(v, arm))
            .collect();
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: p0,
                scrut_ty: I32,
                cases,
                default: BlockTarget::bare(arm),
            },
        );
        b.terminate(arm, RTerm::Return(Some(p0)));
        assert_eq!(b.finish().verify(&table).is_ok(), expect_ok);
    }

    // 4. Invoke privacy rejects shared normal successor; rethrow requires pending exception.
    {
        let mut b = FuncBuilder::new(item, mk_sig(vec![I32], I32));
        let p0 = b.param(I32, OriginId(0));
        let normal = b.block();
        let unwind = b.block();
        let other = b.block();
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: p0,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(0, other)],
                default: BlockTarget::bare(normal),
            },
        );
        b.invoke_effect(
            other,
            ThrowingOpKind::Call {
                callee: RCallee::Nop,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            OriginId(0),
            BlockTarget::bare(normal),
            BlockTarget::bare(unwind),
        );
        b.terminate(normal, RTerm::Return(Some(p0)));
        b.terminate(unwind, RTerm::Throw(None));
        let err = b
            .finish()
            .verify(&table)
            .expect_err("non-private invoke normal block must fail");
        assert!(err.message.contains("private"), "{err}");
    }
    {
        let mut b = FuncBuilder::new(item, mk_sig(vec![I32], I32));
        let _p0 = b.param(I32, OriginId(0));
        let normal = b.block();
        let unwind = b.block();
        b.invoke_effect(
            FuncBuilder::ENTRY,
            ThrowingOpKind::Call {
                callee: RCallee::Nop,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            OriginId(0),
            BlockTarget::bare(normal),
            BlockTarget::bare(unwind),
        );
        b.terminate(normal, RTerm::Throw(None));
        b.terminate(unwind, RTerm::Throw(None));
        let err = b
            .finish()
            .verify(&table)
            .expect_err("rethrow on normal path with no pending exception must fail");
        assert!(err.message.contains("pending exception"), "{err}");
    }
}

#[test]
fn op_slot_and_op_loc_layout_ordering_and_bounds() {
    assert_eq!(std::mem::size_of::<OpSlot>(), 4);
    assert_eq!(std::mem::size_of::<OpLoc>(), 8);

    let p0 = OpSlot::plain(0);
    let p1 = OpSlot::plain(1);
    let p_max = OpSlot::plain((u32::MAX - 1) as usize);
    let inv = OpSlot::invoke();

    assert_eq!(OpSlot::try_plain(0), Some(p0));
    assert_eq!(OpSlot::try_plain((u32::MAX - 1) as usize), Some(p_max));
    assert_eq!(OpSlot::try_plain(u32::MAX as usize), None);

    assert_eq!(p0.kind(), OpSlotKind::Plain(0));
    assert_eq!(p0.plain_index(), Some(0));
    assert!(!p0.is_invoke());

    assert_eq!(inv.kind(), OpSlotKind::Invoke);
    assert_eq!(inv.plain_index(), None);
    assert!(inv.is_invoke());

    assert!(p0 < p1);
    assert!(p1 < p_max);
    assert!(p_max < inv);
    assert!(OpSlotKind::Plain(0) < OpSlotKind::Plain(1));
    assert!(OpSlotKind::Plain(usize::MAX) < OpSlotKind::Invoke);

    let b0_p0 = OpLoc::plain(RBlockId(0), 0);
    let b0_p1 = OpLoc::plain(RBlockId(0), 1);
    let b0_inv = OpLoc::invoke(RBlockId(0));
    let b1_p0 = OpLoc::plain(RBlockId(1), 0);

    assert!(!b0_p0.is_invoke());
    assert_eq!(b0_p0.plain_index(), Some(0));
    assert!(b0_inv.is_invoke());
    assert_eq!(b0_inv.plain_index(), None);

    assert!(b0_p0 < b0_p1);
    assert!(b0_p1 < b0_inv);
    assert!(b0_inv < b1_p0);

    assert_eq!(format!("{p0:?}"), "OpSlot::Plain(0)");
    assert_eq!(format!("{inv:?}"), "OpSlot::Invoke");
}

#[test]
#[should_panic(expected = "OpSlot plain index")]
fn op_slot_plain_rejects_u32_max() {
    let _ = OpSlot::plain(u32::MAX as usize);
}

#[test]
fn defs_compute_func_op_and_ops_with_loc() {
    const I32: TypeId = TypeId(1);
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 303,
        },
        instantiation: 0,
    };
    let sig = Signature {
        arguments: vec![I32],
        result: I32,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };

    let mut b = FuncBuilder::new(item, sig);
    let b0 = FuncBuilder::ENTRY;
    let p0 = b.param(I32, OriginId(1));
    let c0 = b.cell(I32, false, OriginId(2));
    let v_const = b.op(
        b0,
        OpKind::Const(ConstTree::Scalar {
            bits: 7,
            width: IntWidth::W32,
        }),
        I32,
        OriginId(3),
    );
    b.effect(b0, OpKind::CellAlloc(c0), OriginId(4));

    let b1 = b.block();
    let b2 = b.block();
    let b3 = b.block();
    let b4 = b.block();

    let p_norm0 = b.block_param(b1, I32, OriginId(5));
    let p_norm1 = b.block_param(b1, I32, OriginId(6));
    let v_inv = b.invoke_op(
        b0,
        CallLikeThrowingOpKind::Call {
            callee: RCallee::Nop,
            args: vec![p0],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        OriginId(7),
        BlockTarget::new(b1, vec![p0, v_const]),
        BlockTarget::bare(b2),
    );

    let v_copy = b.op(b1, OpKind::Copy(v_inv), I32, OriginId(8));
    b.terminate(b1, RTerm::Return(Some(v_copy)));

    b.invoke_effect(
        b2,
        ThrowingOpKind::Drop {
            root: Root::Cell(c0),
            path: Vec::new(),
            glue: DropGlue::Dynamic,
        },
        OriginId(9),
        BlockTarget::bare(b3),
        BlockTarget::bare(b4),
    );
    b.terminate(b3, RTerm::Return(Some(p0)));
    b.terminate(b4, RTerm::Throw(None));

    // Unbound value slot (never defined by any param or op).
    let v_undef = b.value(I32, OriginId(10));

    let mut func = b.finish();

    // `Defs::compute` across params, plain ops, invoke ops, and unbound values.
    let defs = Defs::compute(&func);
    assert_eq!(defs.len(), func.values.len());
    assert!(!defs.is_empty());

    assert_eq!(
        defs.get(p0),
        Some(DefSite::Param {
            block: b0,
            index: 0,
        })
    );
    assert_eq!(defs.block(p0), Some(b0));
    assert_eq!(defs.op_loc(p0), None);
    assert!(defs.is_param(p0));
    assert_eq!(defs.get(p0).unwrap().as_param(), Some((b0, 0)));

    assert_eq!(
        defs.get(p_norm0),
        Some(DefSite::Param {
            block: b1,
            index: 0,
        })
    );
    assert_eq!(
        defs.get(p_norm1),
        Some(DefSite::Param {
            block: b1,
            index: 1,
        })
    );
    assert_eq!(defs.get(p_norm1).unwrap().as_param(), Some((b1, 1)));
    assert!(defs.is_param(p_norm1));

    let loc_const = OpLoc::plain(b0, 0);
    let loc_alloc = OpLoc::plain(b0, 1);
    let loc_inv = OpLoc::invoke(b0);
    let loc_copy = OpLoc::plain(b1, 0);
    let loc_drop = OpLoc::invoke(b2);

    assert_eq!(defs.get(v_const), Some(DefSite::Op(loc_const)));
    assert_eq!(defs.op_loc(v_const), Some(loc_const));
    assert_eq!(defs.block(v_const), Some(b0));
    assert!(!defs.is_param(v_const));
    assert_eq!(defs.get(v_const).unwrap().as_param(), None);

    assert_eq!(defs.get(v_inv), Some(DefSite::Op(loc_inv)));
    assert_eq!(defs.op_loc(v_inv), Some(loc_inv));
    assert_eq!(defs.block(v_inv), Some(b0));
    assert!(!defs.is_param(v_inv));

    assert_eq!(defs.get(v_copy), Some(DefSite::Op(loc_copy)));
    assert_eq!(defs.op_loc(v_copy), Some(loc_copy));
    assert_eq!(defs.block(v_copy), Some(b1));

    assert_eq!(defs.get(v_undef), None);
    assert_eq!(defs.op_loc(v_undef), None);
    assert_eq!(defs.block(v_undef), None);
    assert!(!defs.is_param(v_undef));

    let oob_val = ValueId(999);
    assert_eq!(defs.get(oob_val), None);
    assert_eq!(defs.op_loc(oob_val), None);
    assert_eq!(defs.block(oob_val), None);
    assert!(!defs.is_param(oob_val));

    assert_eq!(defs.as_slice().len(), func.values.len());
    assert_eq!(defs.as_slice()[v_inv.index()], Some(DefSite::Op(loc_inv)));
    assert!(defs.get(p0).unwrap() < defs.get(v_const).unwrap());

    // `Func::op` / `Func::plain_op` valid and out-of-bounds lookups.
    let op_const = func.op(loc_const).expect("plain op 0 exists");
    assert!(!op_const.is_invoke());
    assert_eq!(op_const.result(), Some(v_const));
    assert_eq!(op_const.origin(), OriginId(3));
    assert_eq!(op_const.as_plain(), Some(&func.blocks[b0].plain_ops[0]));
    assert_eq!(op_const.as_invoke(), None);
    assert_eq!(op_const.as_throwing(), None);
    assert_eq!(func.plain_op(loc_const), Some(op_const.as_op()));

    let op_inv = func.op(loc_inv).expect("invoke op exists");
    assert!(op_inv.is_invoke());
    assert_eq!(op_inv.result(), Some(v_inv));
    assert_eq!(op_inv.origin(), OriginId(7));
    assert_eq!(op_inv.as_plain(), None);
    assert!(op_inv.as_invoke().is_some());
    assert!(matches!(
        op_inv.as_throwing(),
        Some(ThrowingOpRef::Call { .. })
    ));
    assert_eq!(func.plain_op(loc_inv), None);

    // Out-of-bounds plain slot, invoke slot on non-invoke block, out-of-bounds block.
    assert_eq!(func.op(OpLoc::plain(b0, 2)), None);
    assert_eq!(func.plain_op(OpLoc::plain(b0, 2)), None);
    assert_eq!(func.op(OpLoc::invoke(b1)), None);
    assert_eq!(func.plain_op(OpLoc::invoke(b1)), None);
    assert_eq!(func.op(OpLoc::plain(RBlockId(99), 0)), None);
    assert_eq!(func.op(OpLoc::invoke(RBlockId(99))), None);

    // `RBlock::ops_with_loc` and `Func::ops_with_loc` iteration order (forward and reverse).
    let b0_iter = func.block(b0).ops_with_loc(b0);
    assert_eq!(b0_iter.len(), 3);
    let b0_locs: Vec<(OpLoc, bool, Option<ValueId>)> = b0_iter
        .map(|(loc, op)| (loc, op.is_invoke(), op.result()))
        .collect();
    assert_eq!(
        b0_locs,
        vec![
            (loc_const, false, Some(v_const)),
            (loc_alloc, false, None),
            (loc_inv, true, Some(v_inv)),
        ]
    );
    let b0_rev: Vec<OpLoc> = func
        .block(b0)
        .ops_with_loc(b0)
        .rev()
        .map(|(loc, _)| loc)
        .collect();
    assert_eq!(b0_rev, vec![loc_inv, loc_alloc, loc_const]);
    assert_eq!(func.block(b3).ops_with_loc(b3).len(), 0);

    let all_locs: Vec<(OpLoc, bool, Option<ValueId>)> = func
        .ops_with_loc()
        .map(|(loc, op)| (loc, op.is_invoke(), op.result()))
        .collect();
    assert_eq!(
        all_locs,
        vec![
            (loc_const, false, Some(v_const)),
            (loc_alloc, false, None),
            (loc_inv, true, Some(v_inv)),
            (loc_copy, false, Some(v_copy)),
            (loc_drop, true, None),
        ]
    );
    let all_locs_rev: Vec<OpLoc> = func.ops_with_loc().rev().map(|(loc, _)| loc).collect();
    assert_eq!(
        all_locs_rev,
        vec![loc_drop, loc_copy, loc_inv, loc_alloc, loc_const]
    );

    // `Func::op_mut` mutates plain and invoke ops in place and returns `None` out of bounds.
    *func.op_mut(loc_const).unwrap().origin_mut() = OriginId(33);
    *func.op_mut(loc_inv).unwrap().origin_mut() = OriginId(77);
    assert_eq!(func.op(loc_const).unwrap().origin(), OriginId(33));
    assert_eq!(func.op(loc_inv).unwrap().origin(), OriginId(77));
    assert!(func.op_mut(OpLoc::invoke(b1)).is_none());
    assert!(func.op_mut(OpLoc::plain(RBlockId(99), 0)).is_none());
}

fn verified_test_env() -> (Interns, ItemId, Signature, TypeId) {
    use mires_object::jir::semantic::InlineHint;
    use mires_object::jir::types::{IntFacts, JsFacts, LayoutFacts, TypeDescriptor};

    let mut interns = Interns::new();
    let i32_ty = TypeId(1);
    interns.intern_type(TypeDescriptor {
        id: i32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::unknown(true),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: true,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(i32_ty)
        },
    });
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 404,
        },
        instantiation: 0,
    };
    let sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            spread: None,
            caller_location: false,
            inline: InlineHint::None,
        },
        arguments: vec![i32_ty],
        result: i32_ty,
    };
    (interns, item, sig, i32_ty)
}

fn simple_const_func(item: ItemId, sig: Signature, i32_ty: TypeId, bits: u128) -> Func {
    let mut b = FuncBuilder::new(item, sig);
    let _p0 = b.param(i32_ty, OriginId(0));
    let c0 = b.cell(i32_ty, false, OriginId(0));
    b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(c0), OriginId(0));
    let v = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits,
            width: IntWidth::W32,
        }),
        i32_ty,
        OriginId(0),
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v)));
    b.finish()
}

#[test]
fn carrier_policy_union_superset_and_carrier_commit_tokens() {
    let base = CarrierPolicy::BASELINE;
    let fmt = base.with(Carrier::FmtKernel);
    let nbox = base.with(Carrier::NativeBox);
    let nmap = base.with(Carrier::NativeMap);
    let combined = fmt.union(nbox);

    assert!(base.contains(Carrier::Baseline));
    assert!(!base.contains(Carrier::FmtKernel));
    assert!(fmt.contains(Carrier::FmtKernel));
    assert!(combined.allows(Carrier::Baseline));
    assert!(combined.allows(Carrier::FmtKernel));
    assert!(combined.allows(Carrier::NativeBox));
    assert!(!combined.allows(Carrier::NativeMap));

    assert!(combined.is_superset_of(base));
    assert!(combined.is_superset_of(fmt));
    assert!(combined.is_superset_of(nbox));
    assert!(combined.is_superset_of(combined));
    assert!(!fmt.is_superset_of(combined));
    assert!(!combined.is_superset_of(nmap));

    let c_fmt = CarrierCommit::allowing(Carrier::FmtKernel);
    assert_eq!(c_fmt.policy(), fmt);
    let c_both = c_fmt.with(Carrier::NativeBox);
    assert_eq!(c_both.policy(), combined);
    let c_union = CarrierCommit::new(fmt).union(CarrierCommit::allowing(Carrier::NativeMap));
    assert_eq!(c_union.policy(), fmt.union(nmap));
}

#[test]
fn try_commit_carriers_widens_only_authorized_and_only_when_dirty() {
    let (interns, item, sig, i32_ty) = verified_test_env();
    let func = simple_const_func(item, sig, i32_ty, 7);
    let vf: VerifiedFunc<PreAbi> = func
        .into_verified_with_interns(&interns)
        .expect("baseline PreAbi func verifies");
    assert_eq!(vf.carrier_policy(), CarrierPolicy::BASELINE);

    // Read-only closure leaves dirty=false and does NOT widen carrier_policy.
    let (vf, observed, changed) = vf
        .try_commit_carriers(
            &interns.types,
            CarrierCommit::allowing(Carrier::FmtKernel),
            |fm| {
                assert!(!fm.is_dirty());
                fm.values.len()
            },
        )
        .expect("no-op commit succeeds");
    assert_eq!(observed, 2);
    assert!(!changed);
    assert_eq!(vf.carrier_policy(), CarrierPolicy::BASELINE);

    // Mutating to an unauthorized carrier fails verification even with a CarrierCommit.
    let wrong_carrier = vf.clone().try_commit_carriers(
        &interns.types,
        CarrierCommit::allowing(Carrier::FmtKernel),
        |fm| {
            fm.value_mut(ValueId(1)).carrier = Carrier::NativeBox;
        },
    );
    assert!(
        wrong_carrier.is_err(),
        "CarrierCommit for FmtKernel must reject NativeBox",
    );

    // Mutating to an authorized carrier succeeds and widens policy monotonically.
    let (vf, (), changed) = vf
        .try_commit_carriers(
            &interns.types,
            CarrierCommit::allowing(Carrier::NativeBox),
            |fm| {
                fm.value_mut(ValueId(1)).carrier = Carrier::NativeBox;
            },
        )
        .expect("authorized NativeBox commit verifies");
    assert!(changed);
    assert_eq!(
        vf.carrier_policy(),
        CarrierPolicy::BASELINE.with(Carrier::NativeBox)
    );

    // Subsequent commit with a different carrier preserves previously committed carriers via union.
    let (vf, (), changed) = vf
        .try_commit_carriers_with_interns(
            &interns,
            CarrierCommit::allowing(Carrier::NativeMap),
            |fm| {
                fm.value_mut(ValueId(0)).carrier = Carrier::NativeMap;
            },
        )
        .expect("union commit preserves NativeBox and adds NativeMap");
    assert!(changed);
    assert_eq!(
        vf.carrier_policy(),
        CarrierPolicy::BASELINE
            .with(Carrier::NativeBox)
            .with(Carrier::NativeMap)
    );

    // Invalid IR mutation under an authorized commit still fails verification.
    let bad_ir = vf.try_commit_carriers_with_interns(
        &interns,
        CarrierCommit::allowing(Carrier::FmtKernel),
        |fm| {
            *fm.term_mut(RBlockId(0)) = RTerm::Return(Some(ValueId(999)));
        },
    );
    assert!(bad_ir.is_err());
}

#[test]
fn decision_apply_checked_and_run_plan_enforce_zero_trust_invariants() {
    let (mut interns, item, sig, i32_ty) = verified_test_env();
    let fn_sig_id = interns.intern_sig(mires_object::jir::types::SigDescriptor {
        inputs: vec![i32_ty, i32_ty],
        output: i32_ty,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    let fn_ptr_ty = TypeId(2);
    interns.intern_type(mires_object::jir::types::TypeDescriptor {
        id: fn_ptr_ty,
        name: None,
        kind: TypeKind::FnPtr { sig: fn_sig_id },
        layout: mires_object::jir::types::LayoutFacts::unknown(true),
        js: mires_object::jir::types::JsFacts::plain(fn_ptr_ty),
    });

    let vf: VerifiedFunc<PreAbi> = simple_const_func(item, sig, i32_ty, 10)
        .into_verified_with_interns(&interns)
        .expect("valid PreAbi func verifies");

    // `Decision::Skip` returns `(self, out)` untouched without invoking `apply`.
    let (vf, tag) = vf
        .run_plan(
            &interns.types,
            |func| {
                assert_eq!(func.blocks.len(), 1);
                Decision::<&str, u128>::Skip("skipped")
            },
            |_func, _plan| panic!("apply must not run on Decision::Skip"),
        )
        .expect("Decision::Skip succeeds");
    assert_eq!(tag, "skipped");
    assert_eq!(vf.carrier_policy(), CarrierPolicy::BASELINE);

    // `Decision::Rewrite` applies plan and unconditionally re-verifies under `self.policy`.
    let (vf, bits) = vf
        .run_plan_with_interns(
            &interns,
            |_func| Decision::Rewrite(42u128),
            |func, new_bits| {
                func.blocks[RBlockId(0)].plain_ops[1].kind = OpKind::Const(ConstTree::Scalar {
                    bits: new_bits,
                    width: IntWidth::W32,
                });
                new_bits
            },
        )
        .expect("valid Decision::Rewrite verifies");
    assert_eq!(bits, 42);
    assert_eq!(
        vf.blocks[RBlockId(0)].plain_ops[1].kind,
        OpKind::Const(ConstTree::Scalar {
            bits: 42,
            width: IntWidth::W32,
        })
    );

    // Ordinary `apply_checked` / `run_plan` cannot widen `CarrierPolicy`.
    let widened_err = vf
        .clone()
        .apply_checked(&interns.types, Carrier::NativeBox, |func, c| {
            func.values[ValueId(1)].carrier = c;
        })
        .expect_err("apply_checked must reject unauthorized carrier widening");
    assert_eq!(widened_err.0.values[ValueId(1)].carrier, Carrier::NativeBox);
    assert!(
        widened_err.1.message.contains("carrier"),
        "{}",
        widened_err.1
    );

    // Invalid rewrite returns both the failing `Func` and `VerifyError`.
    let invalid_err = vf
        .clone()
        .run_plan(
            &interns.types,
            |_| Decision::Rewrite(ValueId(999)),
            |func, bad_v| {
                func.blocks[RBlockId(0)].term = RTerm::Return(Some(bad_v));
            },
        )
        .expect_err("invalid rewrite must fail verification");
    assert_eq!(
        invalid_err.0.blocks[RBlockId(0)].term,
        RTerm::Return(Some(ValueId(999)))
    );
    assert!(invalid_err.1.message.contains("v999"), "{}", invalid_err.1);

    // `apply_checked_with_interns` catches indirect call signature arity mismatch.
    let sig_mismatch = vf
        .apply_checked_with_interns(&interns, (), |func, ()| {
            let fn_v = func.push_value(fn_ptr_ty, Carrier::Baseline, OriginId(0));
            let res_v = func.push_value(i32_ty, Carrier::Baseline, OriginId(0));
            func.blocks[RBlockId(0)].plain_ops.push(Op {
                result: Some(fn_v),
                origin: OriginId(0),
                kind: OpKind::Const(ConstTree::Address(1)),
            });
            func.blocks[RBlockId(0)].plain_ops.push(Op {
                result: Some(res_v),
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Indirect {
                        function: fn_v,
                        signature: fn_ptr_ty,
                    },
                    args: vec![ValueId(0)], // signature expects 2 args!
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            });
            func.blocks[RBlockId(0)].term = RTerm::Return(Some(res_v));
        })
        .expect_err("apply_checked_with_interns must check indirect sigs");
    assert!(
        sig_mismatch.1.message.contains("signature expects 2"),
        "{}",
        sig_mismatch.1
    );
}

#[test]
fn func_mut_and_rblock_mut_track_every_mutation_and_subpass() {
    let (interns, item, sig, i32_ty) = verified_test_env();
    let vf: VerifiedFunc<PreAbi> = simple_const_func(item, sig, i32_ty, 5)
        .into_verified_with_interns(&interns)
        .expect("valid PreAbi func verifies");

    // 1. Read-only access (including `block_mut`, `get_block_mut`, and out-of-bounds/missing
    //    mut lookups) leaves `dirty == false`.
    let (vf, (), changed) = vf
        .try_pass_tracked_with_interns(&interns, |fm| {
            assert_eq!(fm.as_func().blocks.len(), 1);
            assert_eq!(fm.values.len(), 2);
            assert!(!fm.is_dirty());
            assert!(fm.op_mut(OpLoc::plain(RBlockId(0), 99)).is_none());
            assert!(fm.op_mut(OpLoc::invoke(RBlockId(0))).is_none());
            assert!(fm.get_block_mut(RBlockId(99)).is_none());
            {
                let mut blk = fm.block_mut(RBlockId(0));
                assert_eq!(blk.as_block().plain_ops.len(), 2);
                assert!(!blk.is_dirty());
                assert!(blk.invoke_op_mut().is_none());
                assert!(blk.op_mut(99).is_none());
                assert!(blk.op_at_mut(OpSlot::invoke()).is_none());
                assert!(!blk.is_dirty());
            }
            assert!(!fm.is_dirty());
        })
        .expect("read-only tracked pass succeeds");
    assert!(!changed);

    // 2. Every mutating accessor marks dirty; mutating to invalid IR ALWAYS fails verification
    //    even if the closure claims nothing changed (`false`).
    let sneaky_err = vf
        .clone()
        .try_pass_tracked(&interns.types, |fm| {
            *fm.block_mut(RBlockId(0)).term_mut() = RTerm::Return(Some(ValueId(999)));
            assert!(fm.is_dirty());
            false // pass tries to claim "unchanged", but FuncMut forces re-verification!
        })
        .expect_err("dirty FuncMut must re-verify unconditionally");
    assert!(sneaky_err.message.contains("v999"), "{sneaky_err}");

    // 3. Unauthorized carrier mutation through `FuncMut` fails verification.
    let carrier_err = vf
        .clone()
        .try_pass_tracked(&interns.types, |fm| {
            fm.value_mut(ValueId(1)).carrier = Carrier::FmtKernel;
        })
        .expect_err("try_pass_tracked must never widen CarrierPolicy");
    assert!(carrier_err.message.contains("carrier"), "{carrier_err}");

    // 4. Exercise remaining mutating accessors on `FuncMut` and `RBlockMut` via `FuncMut::track`.
    let mut raw = vf.as_func().clone();
    let check_dirty = |mutate: fn(&mut FuncMut<'_>)| {
        let mut copy = raw.clone();
        let ((), dirty) = FuncMut::track(&mut copy, |fm| {
            assert!(!fm.is_dirty());
            mutate(fm);
            assert!(fm.is_dirty());
        });
        assert!(dirty);
    };
    check_dirty(|fm| {
        let _ = fm.raw_mut();
    });
    check_dirty(|fm| {
        let _ = fm.item_mut();
    });
    check_dirty(|fm| {
        let _ = fm.sig_mut();
    });
    check_dirty(|fm| {
        let _ = fm.blocks_mut();
    });
    check_dirty(|fm| {
        let _ = fm.values_mut();
    });
    check_dirty(|fm| {
        let _ = fm.value_mut(ValueId(0));
    });
    check_dirty(|fm| {
        let _ = fm.cells_mut();
    });
    check_dirty(|fm| {
        let _ = fm.cell_mut(CellId(0));
    });
    check_dirty(|fm| {
        let _ = fm.params_mut();
    });
    check_dirty(|fm| {
        let _ = fm.push_value(TypeId(1), Carrier::Baseline, OriginId(0));
    });
    check_dirty(|fm| {
        assert!(fm.op_mut(OpLoc::plain(RBlockId(0), 0)).is_some());
    });
    check_dirty(|fm| {
        let _ = fm.plain_ops_mut(RBlockId(0));
    });
    check_dirty(|fm| {
        let _ = fm.term_mut(RBlockId(0));
    });
    check_dirty(|fm| {
        fm.mark_dirty();
    });
    check_dirty(|fm| {
        let _ = fm.block_mut(RBlockId(0)).raw_mut();
    });
    check_dirty(|fm| {
        let _ = fm.block_mut(RBlockId(0)).params_mut();
    });
    check_dirty(|fm| {
        let _ = fm.block_mut(RBlockId(0)).plain_ops_mut();
    });
    check_dirty(|fm| {
        assert!(fm.block_mut(RBlockId(0)).op_mut(0).is_some());
    });
    check_dirty(|fm| {
        assert!(fm
            .block_mut(RBlockId(0))
            .op_at_mut(OpSlot::plain(0))
            .is_some());
    });
    check_dirty(|fm| {
        let _ = fm.block_mut(RBlockId(0)).all_ops_mut();
    });
    check_dirty(|fm| {
        fm.block_mut(RBlockId(0)).visit_values_mut(|_| {});
    });

    // 5. `track_subpass` isolates per-round dirty status and propagates upward even on panic.
    let ((), outer_dirty) = FuncMut::track(&mut raw, |fm| {
        let ((), r0_dirty) = fm.track_subpass(|sub| {
            let _ = sub.blocks.len();
        });
        assert!(!r0_dirty);
        assert!(!fm.is_dirty());

        let ((), r1_dirty) = fm.track_subpass(|sub| {
            sub.plain_ops_mut(RBlockId(0))[1].kind = OpKind::Const(ConstTree::Scalar {
                bits: 88,
                width: IntWidth::W32,
            });
        });
        assert!(r1_dirty);
        assert!(fm.is_dirty());

        let ((), r2_dirty) = fm.track_subpass(|sub| {
            let _ = sub.values.len();
        });
        assert!(!r2_dirty);
        assert!(fm.is_dirty());
    });
    assert!(outer_dirty);

    let mut unwind_raw = vf.as_func().clone();
    let ((), unwind_dirty) = FuncMut::track(&mut unwind_raw, |fm| {
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = fm.track_subpass(|sub| {
                sub.mark_dirty();
                panic!("simulated subpass panic");
            });
        }));
        assert!(res.is_err());
        assert!(
            fm.is_dirty(),
            "RAII PropagateDirty guard must propagate dirty flag across unwind",
        );
    });
    assert!(unwind_dirty);
}

#[test]
fn spill_ops_rejected_in_pre_abi_and_allowed_in_abi_rewritten() {
    const {
        assert!(!PreAbi::ALLOWS_SPILLS);
        assert!(AbiRewritten::ALLOWS_SPILLS);
        assert!(AnyStage::ALLOWS_SPILLS);
    }

    let (interns, item, sig, i32_ty) = verified_test_env();
    let slot1 = SpillSlot::new(1).expect("slot 1 is non-zero");

    // 1. Function with `SpillWrite` + `SpillRead` fails `PreAbi` entry across all constructors.
    let mut spill_b = FuncBuilder::new(item, sig.clone());
    let p0 = spill_b.param(i32_ty, OriginId(0));
    spill_b.effect(
        FuncBuilder::ENTRY,
        OpKind::SpillWrite {
            index: slot1,
            v: p0,
        },
        OriginId(0),
    );
    let r = spill_b.op(
        FuncBuilder::ENTRY,
        OpKind::SpillRead(slot1),
        i32_ty,
        OriginId(0),
    );
    spill_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
    let spill_func = spill_b.finish();

    let err = spill_func
        .clone()
        .into_verified::<PreAbi>(&interns.types)
        .expect_err("PreAbi must reject SpillWrite/SpillRead");
    assert!(
        err.message.contains("not allowed before ABI rewriting"),
        "{err}"
    );
    assert!(spill_func
        .clone()
        .into_verified_with_interns::<PreAbi>(&interns)
        .is_err());
    assert!(spill_func
        .clone()
        .try_into_verified_with_interns::<PreAbi>(&interns)
        .is_err());
    assert!(spill_func
        .clone()
        .into_verified_carriers::<PreAbi>(&interns.types, CarrierPolicy::BASELINE)
        .is_err());
    assert!(spill_func
        .clone()
        .into_verified_carriers_with_interns::<PreAbi>(&interns, CarrierPolicy::BASELINE)
        .is_err());
    assert!(spill_func
        .verify_stage::<PreAbi>(&interns.types, CarrierPolicy::BASELINE)
        .is_err());
    // Stage-agnostic `Func::verify` and `AnyStage` accept valid spill ops.
    assert!(spill_func.verify(&interns.types).is_ok());
    assert!(spill_func.into_verified::<AnyStage>(&interns.types).is_ok());

    // 2. `SpillRead` alone and `SpillWrite` hidden in an unreachable block are also rejected in `PreAbi`.
    let mut unreachable_spill = FuncBuilder::new(item, sig.clone());
    let up0 = unreachable_spill.param(i32_ty, OriginId(0));
    let dead = unreachable_spill.block();
    unreachable_spill.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(up0)));
    let dead_r = unreachable_spill.op(dead, OpKind::SpillRead(slot1), i32_ty, OriginId(0));
    unreachable_spill.terminate(dead, RTerm::Return(Some(dead_r)));
    let err = unreachable_spill
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect_err("PreAbi must reject SpillRead even in an unreachable block");
    assert!(err.message.contains("SpillRead"), "{err}");

    // 3. Valid `PreAbi` function rejects inserting spill ops through any PreAbi pass.
    let pre: VerifiedFunc<PreAbi> = simple_const_func(item, sig, i32_ty, 1)
        .into_verified_with_interns(&interns)
        .expect("clean PreAbi func verifies");

    assert!(pre
        .clone()
        .try_pass_tracked_with_interns(&interns, |fm| {
            fm.plain_ops_mut(RBlockId(0)).push(Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::SpillWrite {
                    index: slot1,
                    v: ValueId(0),
                },
            });
        })
        .is_err());
    assert!(pre
        .clone()
        .apply_checked(&interns.types, (), |func, ()| {
            let sr = func.push_value(i32_ty, Carrier::Baseline, OriginId(0));
            func.blocks[RBlockId(0)].plain_ops.push(Op {
                result: Some(sr),
                origin: OriginId(0),
                kind: OpKind::SpillRead(slot1),
            });
            func.blocks[RBlockId(0)].term = RTerm::Return(Some(sr));
        })
        .is_err());

    // 4. Transitioning to `AbiRewritten` via `try_rewrite_to_abi_with_interns` allows valid
    //    `SpillWrite` + `SpillRead`, and subsequent `AbiRewritten` & `AnyStage` passes accept them.
    let (abi, ()) = pre
        .try_rewrite_to_abi_with_interns(&interns, |func| {
            func.blocks[RBlockId(0)].plain_ops.push(Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::SpillWrite {
                    index: slot1,
                    v: ValueId(0),
                },
            });
            let sr = func.push_value(i32_ty, Carrier::Baseline, OriginId(0));
            func.blocks[RBlockId(0)].plain_ops.push(Op {
                result: Some(sr),
                origin: OriginId(0),
                kind: OpKind::SpillRead(slot1),
            });
            func.blocks[RBlockId(0)].term = RTerm::Return(Some(sr));
        })
        .expect("AbiRewritten accepts valid SpillWrite + SpillRead");

    // Subsequent tracked pass on `AbiRewritten` keeps valid spill ops verified.
    let (abi, (), changed) = abi
        .try_pass_tracked_with_interns(&interns, |fm| {
            fm.plain_ops_mut(RBlockId(0))[1].kind = OpKind::Const(ConstTree::Scalar {
                bits: 9,
                width: IntWidth::W32,
            });
        })
        .expect("AbiRewritten tracked pass preserves spill legality");
    assert!(changed);

    // Invalid `SpillWrite` operand still fails verification in `AbiRewritten`.
    let bad_spill = abi.clone().try_pass_tracked(&interns.types, |fm| {
        fm.plain_ops_mut(RBlockId(0)).push(Op {
            result: None,
            origin: OriginId(0),
            kind: OpKind::SpillWrite {
                index: slot1,
                v: ValueId(999),
            },
        });
    });
    assert!(bad_spill.is_err());

    // Erasing `AbiRewritten` (with spills) to `AnyStage` stays verifiable on later passes.
    let erased: VerifiedFunc<AnyStage> = abi.erase_stage();
    let (_, (), changed) = erased
        .try_pass_tracked_with_interns(&interns, |fm| {
            fm.plain_ops_mut(RBlockId(0))[1].kind = OpKind::Const(ConstTree::Scalar {
                bits: 11,
                width: IntWidth::W32,
            });
        })
        .expect("erased AbiRewritten with spills remains valid under AnyStage");
    assert!(changed);
}

#[test]
fn try_apply_checked_verifies_stage_interns_and_carriers_and_drops_on_abort() {
    let (mut interns, item, _, i32_ty) = verified_test_env();
    let zero_sig_id = interns.intern_sig(mires_object::jir::types::SigDescriptor {
        inputs: Vec::new(),
        output: i32_ty,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    let fn_ty = TypeId(2);
    interns.intern_type(mires_object::jir::types::TypeDescriptor {
        id: fn_ty,
        name: None,
        kind: TypeKind::FnPtr { sig: zero_sig_id },
        layout: mires_object::jir::types::LayoutFacts::unknown(true),
        js: mires_object::jir::types::JsFacts::plain(fn_ty),
    });
    let sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            spread: None,
            caller_location: false,
            inline: mires_object::jir::semantic::InlineHint::None,
        },
        arguments: vec![fn_ty],
        result: i32_ty,
    };
    let mut b = FuncBuilder::new(item, sig);
    let entry = FuncBuilder::ENTRY;
    let fp = b.param(fn_ty, OriginId(0));
    let c = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        i32_ty,
        OriginId(0),
    );
    b.terminate(entry, RTerm::Return(Some(c)));
    let vf: VerifiedFunc<PreAbi> = b
        .finish()
        .into_verified_with_interns(&interns)
        .expect("valid PreAbi func");

    // Aborting inside `apply` drops any partial invalid mutation without invoking the verifier.
    let aborted: Result<(VerifiedFunc<PreAbi>, ()), Option<VerifyError>> =
        vf.clone().try_apply_checked_with_interns(
            &interns,
            (),
            |func, ()| {
                func.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(999)));
                Err(None)
            },
            Some,
        );
    assert!(matches!(aborted, Err(None)));

    // Valid rewrite commits and preserves `PreAbi` + `CarrierPolicy::BASELINE`.
    let (updated, val) = vf
        .clone()
        .try_apply_checked_with_interns(
            &interns,
            77u128,
            |func, bits| {
                func.blocks[RBlockId(0)].plain_ops[0].kind = OpKind::Const(ConstTree::Scalar {
                    bits,
                    width: IntWidth::W32,
                });
                Ok::<u128, VerifyError>(bits)
            },
            |err| err,
        )
        .expect("valid rewrite commits");
    assert_eq!(val, 77);
    assert_eq!(updated.carrier_policy(), CarrierPolicy::BASELINE);

    // Rejects unauthorized carrier widening.
    let bad_carrier = vf.clone().try_apply_checked(
        &interns.types,
        (),
        |func, ()| {
            func.values[c].carrier = Carrier::NativeBox;
            Ok::<(), VerifyError>(())
        },
        |err| err,
    );
    assert!(bad_carrier.is_err());

    // Rejects `SpillWrite` in `PreAbi`.
    let slot1 = SpillSlot::new(1).expect("non-zero");
    let bad_spill = vf.clone().try_apply_checked_with_interns(
        &interns,
        (),
        |func, ()| {
            func.blocks[RBlockId(0)].plain_ops.push(Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::SpillWrite { index: slot1, v: c },
            });
            Ok::<(), VerifyError>(())
        },
        |err| err,
    );
    assert!(bad_spill.is_err());

    // `try_apply_checked_with_interns` catches indirect call signature arity mismatch.
    let bad_indirect = vf.try_apply_checked_with_interns(
        &interns,
        (),
        |func, ()| {
            func.blocks[RBlockId(0)].plain_ops.push(Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Indirect {
                        function: fp,
                        signature: fn_ty,
                    },
                    args: vec![c],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            });
            Ok::<(), VerifyError>(())
        },
        |err| err,
    );
    assert!(bad_indirect.is_err());
}

#[test]
fn typed_array_kind_tier1_and_native_map_storage_helpers() {
    for (idx, kind) in TypedArrayKind::ALL.into_iter().enumerate() {
        assert_eq!(kind.raw_tag(), idx as u8);
        assert_eq!(TypedArrayKind::from_raw_kind(idx as u8), Some(kind));
        assert_eq!(TypedArrayKind::from_ctor_name(kind.ctor_name()), Some(kind));
        assert!(!kind.suffix().is_empty());
        assert_eq!(Tier1ValKind::Typed(kind).code(), idx as i8);
        assert!(!Tier1ValKind::Typed(kind).is_js_array());
    }
    assert_eq!(TypedArrayKind::from_raw_kind(8), None);
    assert_eq!(TypedArrayKind::from_ctor_name("BigInt64Array"), None);
    assert_eq!(TypedArrayKind::U8.ctor_name(), "Uint8Array");
    assert_eq!(TypedArrayKind::F64.suffix(), "f64");

    assert_eq!(Tier1KeyKind::U32.code(), 0);
    assert_eq!(Tier1KeyKind::I32.code(), 1);
    assert_eq!(Tier1KeyKind::F64.code(), 2);
    assert_eq!(Tier1ValKind::None.code(), -1);
    assert!(!Tier1ValKind::None.is_js_array());
    assert_eq!(Tier1ValKind::JsArray.code(), 8);
    assert!(Tier1ValKind::JsArray.is_js_array());

    let js_map = NativeMapMeta {
        map_ty: TypeId(3),
        key_ty: TypeId(1),
        storage: NativeMapStorage::JsMap {
            val_ty: TypeId(2),
            unboxed_values: true,
            preserve_key: false,
            is_btree_str: true,
        },
        checks_hash_capacity: false,
    };
    assert_eq!(js_map.kind(), NativeMapKind::JsMap);
    assert_eq!(js_map.val_ty(), Some(TypeId(2)));
    assert!(!js_map.is_tier1());
    assert!(!js_map.is_set());
    assert!(js_map.unboxed_values());
    assert!(!js_map.preserve_key());
    assert!(js_map.is_btree_str());
    assert_eq!(js_map.tier1_layout(), None);
    assert_eq!(js_map.tier1_key(), None);
    assert_eq!(js_map.tier1_val(), None);

    let js_set = NativeMapMeta {
        map_ty: TypeId(3),
        key_ty: TypeId(1),
        storage: NativeMapStorage::JsSet,
        checks_hash_capacity: true,
    };
    assert_eq!(js_set.kind(), NativeMapKind::JsSet);
    assert_eq!(js_set.val_ty(), None);
    assert!(!js_set.is_tier1());
    assert!(js_set.is_set());
    assert!(!js_set.unboxed_values());
    assert!(!js_set.preserve_key());
    assert!(!js_set.is_btree_str());
    assert_eq!(js_set.tier1_layout(), None);
    assert_eq!(js_set.tier1_key(), None);
    assert_eq!(js_set.tier1_val(), None);

    let t1_layout = Tier1Layout {
        key: Tier1KeyKind::F64,
        val: Tier1ValKind::Typed(TypedArrayKind::U32),
        key_is_bool: false,
    };
    let t1_map = NativeMapMeta {
        map_ty: TypeId(3),
        key_ty: TypeId(1),
        storage: NativeMapStorage::Tier1Map {
            val_ty: TypeId(2),
            layout: t1_layout,
        },
        checks_hash_capacity: true,
    };
    assert_eq!(t1_map.kind(), NativeMapKind::Tier1Map);
    assert_eq!(t1_map.val_ty(), Some(TypeId(2)));
    assert!(t1_map.is_tier1());
    assert!(!t1_map.is_set());
    assert!(!t1_map.unboxed_values());
    assert!(!t1_map.preserve_key());
    assert!(!t1_map.is_btree_str());
    assert_eq!(t1_map.tier1_layout(), Some(t1_layout));
    assert_eq!(t1_map.tier1_key(), Some((Tier1KeyKind::F64, false)));
    assert_eq!(
        t1_map.tier1_val(),
        Some(Tier1ValKind::Typed(TypedArrayKind::U32))
    );

    let t1_set = NativeMapMeta {
        map_ty: TypeId(3),
        key_ty: TypeId(2),
        storage: NativeMapStorage::Tier1Set {
            key: Tier1KeyKind::U32,
            key_is_bool: true,
        },
        checks_hash_capacity: true,
    };
    assert_eq!(t1_set.kind(), NativeMapKind::Tier1Set);
    assert_eq!(t1_set.val_ty(), None);
    assert!(t1_set.is_tier1());
    assert!(t1_set.is_set());
    assert_eq!(
        t1_set.tier1_layout(),
        Some(Tier1Layout {
            key: Tier1KeyKind::U32,
            val: Tier1ValKind::None,
            key_is_bool: true,
        })
    );
    assert_eq!(t1_set.tier1_key(), Some((Tier1KeyKind::U32, true)));
    assert_eq!(t1_set.tier1_val(), Some(Tier1ValKind::None));
}

#[test]
fn native_map_key_visitors_and_verifier_checks() {
    let mut pair = NativeMapKey::PackedPair {
        first: ValueId(1),
        second: ValueId(2),
        a_bits: 16,
        b_bits: 16,
        a_bool: false,
        b_bool: false,
    };
    assert_eq!(pair.primary_val(), ValueId(1));
    assert_eq!(pair.preserve_orig(), None);
    assert!(!pair.reads_memory());
    let mut uses = Vec::new();
    pair.for_each_use(|v| uses.push(v));
    assert_eq!(uses, vec![ValueId(1), ValueId(2)]);
    pair.visit_values_mut(|v| v.0 += 10);
    assert_eq!(
        pair,
        NativeMapKey::PackedPair {
            first: ValueId(11),
            second: ValueId(12),
            a_bits: 16,
            b_bits: 16,
            a_bool: false,
            b_bool: false,
        }
    );

    let mut owned = NativeMapKey::OwnedString {
        val: ValueId(3),
        preserve_orig: Some(ValueId(4)),
    };
    assert_eq!(owned.primary_val(), ValueId(3));
    assert_eq!(owned.preserve_orig(), Some(ValueId(4)));
    assert!(owned.reads_memory());
    uses.clear();
    owned.for_each_use(|v| uses.push(v));
    assert_eq!(uses, vec![ValueId(3), ValueId(4)]);
    owned.visit_values_mut(|v| v.0 += 5);
    assert_eq!(
        owned,
        NativeMapKey::OwnedString {
            val: ValueId(8),
            preserve_orig: Some(ValueId(9)),
        }
    );

    let direct = NativeMapKey::Direct {
        val: ValueId(0),
        is_bool: true,
    };
    assert!(!direct.reads_memory());
    assert_eq!(direct.preserve_orig(), None);

    // Verifier checks NativeMapMeta types and action/storage compatibility.
    let table = test_type_table();
    const I32: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const PAIR: TypeId = TypeId(3);

    let js_map_meta = NativeMapMeta {
        map_ty: PAIR,
        key_ty: I32,
        storage: NativeMapStorage::JsMap {
            val_ty: BOOL,
            unboxed_values: false,
            preserve_key: false,
            is_btree_str: false,
        },
        checks_hash_capacity: false,
    };
    let js_set_meta = NativeMapMeta {
        map_ty: PAIR,
        key_ty: I32,
        storage: NativeMapStorage::JsSet,
        checks_hash_capacity: false,
    };
    let bad_ty_meta = NativeMapMeta {
        map_ty: TypeId(999),
        ..js_map_meta
    };

    // Valid JsMap Has verifies.
    let good = verify_single_block_func(vec![PAIR, I32], BOOL, |b, p| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: js_map_meta,
                action: NativeMapAction::Has {
                    map: p[0],
                    key: NativeMapKey::Direct {
                        val: p[1],
                        is_bool: false,
                    },
                },
            })),
            BOOL,
            OriginId(0),
        )
    });
    good.verify(&table).expect("valid NativeMap::Has verifies");

    // Unregistered meta.map_ty fails verification.
    let bad_ty = verify_single_block_func(vec![PAIR], I32, |b, p| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: bad_ty_meta,
                action: NativeMapAction::Len { map: p[0] },
            })),
            I32,
            OriginId(0),
        )
    });
    assert!(bad_ty.verify(&table).is_err());

    // Tier1Field on JsMap fails verification.
    let bad_t1 = verify_single_block_func(vec![PAIR], I32, |b, p| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: js_map_meta,
                action: NativeMapAction::Tier1Field {
                    map: p[0],
                    field: Tier1ArrayField::Ctrl,
                },
            })),
            I32,
            OriginId(0),
        )
    });
    assert!(bad_t1.verify(&table).is_err());

    // SetInsert on JsMap fails verification.
    let bad_set_insert = verify_single_block_func(vec![PAIR, I32], BOOL, |b, p| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: js_map_meta,
                action: NativeMapAction::SetInsert {
                    map: p[0],
                    key: NativeMapKey::Direct {
                        val: p[1],
                        is_bool: false,
                    },
                },
            })),
            BOOL,
            OriginId(0),
        )
    });
    assert!(bad_set_insert.verify(&table).is_err());

    // Insert on JsSet fails verification.
    let bad_map_insert = verify_single_block_func(vec![PAIR, I32, BOOL], BOOL, |b, p| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: js_set_meta,
                action: NativeMapAction::Insert {
                    map: p[0],
                    key: NativeMapKey::Direct {
                        val: p[1],
                        is_bool: false,
                    },
                    val: p[2],
                },
            })),
            BOOL,
            OriginId(0),
        )
    });
    assert!(bad_map_insert.verify(&table).is_err());
}

fn native_rc_test_type_table() -> TypeTable {
    use std::num::NonZeroU64;

    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, PointerForm, TypeDescriptor,
    };

    let make = |id: u128, kind: TypeKind, is_indirect: bool, shape: JsShape| TypeDescriptor {
        id: TypeId(id),
        name: None,
        kind,
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect,
            needs_clone: is_indirect,
            crosses_transparent_union: false,
            transparent: None,
            peeled: TypeId(id),
            byte_element: false,
            shape,
            is_freeze: false,
        },
    };

    let mut table = TypeTable::new();
    // 1: i32, 2: bool, 3: usize (unsigned W32)
    table.insert(make(
        1,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        false,
        JsShape::Int(IntFacts {
            signed: true,
            width: IntWidth::W32,
        }),
    ));
    table.insert(make(2, TypeKind::Bool, false, JsShape::Plain));
    table.insert(make(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        false,
        JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        }),
    ));
    // 4: indirect struct Pair { a: i32, b: bool }
    let pair_fields = IndexVec::from(vec![
        FieldDescriptor {
            key: FieldKey::Name(StrId(0)),
            ty: TypeId(1),
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(StrId(1)),
            ty: TypeId(2),
            offset: 4,
        },
    ]);
    table.insert(make(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 20,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(2),
                fields: pair_fields,
                meta: StructMeta::default(),
            },
        },
        true,
        JsShape::Plain,
    ));
    // 5: *const i32, 6: &i32
    table.insert(make(
        5,
        TypeKind::RawPointer {
            pointee: TypeId(1),
            mutable: false,
        },
        false,
        JsShape::Pointer(PointerForm::Slot),
    ));
    table.insert(make(
        6,
        TypeKind::Reference {
            pointee: TypeId(1),
            mutable: false,
        },
        false,
        JsShape::Pointer(PointerForm::Slot),
    ));
    // 7: [i32], 8: str, 9: dyn Trait
    table.insert(make(7, TypeKind::Slice(TypeId(1)), true, JsShape::Plain));
    table.insert(make(8, TypeKind::Str, true, JsShape::Plain));
    table.insert(make(
        9,
        TypeKind::Dynamic {
            principal: None,
            auto: Vec::new(),
        },
        true,
        JsShape::Plain,
    ));
    // 10: handle Rc<T>, 11: handle Weak<T>, 12: () (ZST)
    table.insert(make(10, TypeKind::Opaque, false, JsShape::Plain));
    table.insert(make(11, TypeKind::Opaque, false, JsShape::Plain));
    table.insert(TypeDescriptor {
        id: TypeId(12),
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(TypeId(12)),
    });
    table
}

fn rc_meta(
    handle_ty: Option<TypeId>,
    pointee_ty: TypeId,
    tier: NativeRcTier,
    pointee: NativeRcPointeeShape,
    drop_is_noop: bool,
    ephemeral_weak: bool,
) -> NativeRcMeta {
    NativeRcMeta {
        handle_ty,
        pointee_ty,
        tier,
        pointee,
        drop_is_noop,
        ephemeral_weak,
    }
}

#[test]
fn native_rc_tier_meta_and_visitors() {
    let free = NativeRcTier::CountFree;
    assert!(free.is_count_free());
    assert!(!free.is_intrusive());
    assert!(!free.count_observed());
    assert!(!free.needs_raw_map());

    let counted = NativeRcTier::Counted {
        count_observed: true,
        needs_raw_map: false,
    };
    assert!(!counted.is_count_free());
    assert!(!counted.is_intrusive());
    assert!(counted.count_observed());
    assert!(!counted.needs_raw_map());

    let intrusive = NativeRcTier::Intrusive {
        count_observed: false,
        needs_raw_map: true,
    };
    assert!(!intrusive.is_count_free());
    assert!(intrusive.is_intrusive());
    assert!(!intrusive.count_observed());
    assert!(intrusive.needs_raw_map());

    // Type visitors cover handle_ty, pointee_ty, Slice::elem_ty, and DowncastUnchecked::target_rc_ty.
    let mut slice_meta = rc_meta(
        Some(TypeId(10)),
        TypeId(7),
        counted,
        NativeRcPointeeShape::Slice { elem_ty: TypeId(1) },
        true,
        false,
    );
    assert_eq!(slice_meta.pointee.elem_ty(), Some(TypeId(1)));
    assert_eq!(NativeRcPointeeShape::Sized.elem_ty(), None);
    let mut seen_tys = Vec::new();
    slice_meta.for_each_type(|ty| seen_tys.push(ty));
    assert_eq!(seen_tys, vec![TypeId(10), TypeId(7), TypeId(1)]);
    slice_meta.visit_types_mut(|ty| ty.0 += 100);
    assert_eq!(slice_meta.handle_ty, Some(TypeId(110)));
    assert_eq!(slice_meta.pointee_ty, TypeId(107));
    assert_eq!(
        slice_meta.pointee,
        NativeRcPointeeShape::Slice {
            elem_ty: TypeId(101)
        }
    );

    let mut downcast = NativeRcOp {
        meta: rc_meta(
            Some(TypeId(10)),
            TypeId(9),
            counted,
            NativeRcPointeeShape::Dyn,
            false,
            false,
        ),
        action: NativeRcAction::DowncastUnchecked {
            rc: ValueId(1),
            target_rc_ty: TypeId(4),
        },
    };
    seen_tys.clear();
    downcast.for_each_type(|ty| seen_tys.push(ty));
    assert_eq!(seen_tys, vec![TypeId(10), TypeId(9), TypeId(4)]);
    downcast.visit_types_mut(|ty| ty.0 += 10);
    assert_eq!(downcast.meta.handle_ty, Some(TypeId(20)));
    assert_eq!(downcast.meta.pointee_ty, TypeId(19));
    assert_eq!(
        downcast.action,
        NativeRcAction::DowncastUnchecked {
            rc: ValueId(1),
            target_rc_ty: TypeId(14),
        }
    );

    // Value visitors across 0-arg, 1-arg, and 2-arg actions.
    let mut cyclic_alloc = NativeRcAction::NewCyclicAlloc;
    let mut uses = Vec::new();
    cyclic_alloc.for_each_use(|v| uses.push(v));
    assert!(uses.is_empty());
    cyclic_alloc.visit_values_mut(|v| v.0 += 1);
    assert_eq!(cyclic_alloc, NativeRcAction::NewCyclicAlloc);

    let mut init = NativeRcOp {
        meta: rc_meta(
            Some(TypeId(10)),
            TypeId(1),
            counted,
            NativeRcPointeeShape::Sized,
            true,
            false,
        ),
        action: NativeRcAction::NewCyclicInit {
            weak: ValueId(2),
            val: ValueId(5),
        },
    };
    init.for_each_use(|v| uses.push(v));
    assert_eq!(uses, vec![ValueId(2), ValueId(5)]);
    init.visit_values_mut(|v| v.0 += 10);
    assert_eq!(
        init.action,
        NativeRcAction::NewCyclicInit {
            weak: ValueId(12),
            val: ValueId(15),
        }
    );

    let mut ptr_eq = NativeRcAction::PtrEq {
        lhs: ValueId(3),
        rhs: ValueId(4),
        check_meta: true,
    };
    uses.clear();
    ptr_eq.for_each_use(|v| uses.push(v));
    assert_eq!(uses, vec![ValueId(3), ValueId(4)]);
    ptr_eq.visit_values_mut(|v| v.0 += 20);
    assert_eq!(
        ptr_eq,
        NativeRcAction::PtrEq {
            lhs: ValueId(23),
            rhs: ValueId(24),
            check_meta: true,
        }
    );

    // Effect-only vs value-producing actions and weak/alloc classification.
    let v0 = ValueId(0);
    let v1 = ValueId(1);
    for effect_action in [
        NativeRcAction::Drop { recv: v0 },
        NativeRcAction::DetachWeak { recv: v0 },
        NativeRcAction::IncStrong { ptr: v0 },
        NativeRcAction::DecStrong { ptr: v0 },
        NativeRcAction::WeakDrop { recv: v0 },
    ] {
        assert_eq!(effect_action.produces_value(), Some(false));
        assert!(effect_action.op_name().starts_with("NativeRc::"));
    }
    for weak_action in [
        NativeRcAction::WeakNew,
        NativeRcAction::WeakClone { recv: v0 },
        NativeRcAction::WeakDrop { recv: v0 },
        NativeRcAction::WeakUpgrade { recv: v0 },
        NativeRcAction::WeakStrongCount { recv: v0 },
        NativeRcAction::WeakWeakCount { recv: v0 },
        NativeRcAction::WeakPtrEq { lhs: v0, rhs: v1 },
        NativeRcAction::WeakAsPtr { recv: v0 },
        NativeRcAction::WeakIntoRaw { weak: v0 },
        NativeRcAction::WeakFromRaw { ptr: v0 },
    ] {
        assert!(weak_action.is_weak_action());
    }
    assert!(!NativeRcAction::Downgrade { recv: v0 }.is_weak_action());
    assert!(!NativeRcAction::DetachWeak { recv: v0 }.is_weak_action());
    assert!(!NativeRcAction::WeakCount { recv: v0 }.is_weak_action());

    for alloc_action in [
        NativeRcAction::New { val: v0 },
        NativeRcAction::FromVec { vec: v0 },
        NativeRcAction::FromSliceCopy { slice: v0 },
        NativeRcAction::FromStr { s: v0 },
        NativeRcAction::FromString { s: v0 },
        NativeRcAction::NewCyclicAlloc,
        NativeRcAction::WeakNew,
    ] {
        assert!(alloc_action.is_alloc());
        assert_eq!(alloc_action.produces_value(), Some(true));
    }
    assert!(!NativeRcAction::NewCyclicInit { weak: v0, val: v1 }.is_alloc());
    assert!(!NativeRcAction::DetachWeak { recv: v0 }.is_alloc());
}

#[test]
fn native_rc_effects_alloc_read_and_raw_ptr() {
    let v0 = ValueId(0);
    let v1 = ValueId(1);
    let counted = NativeRcTier::Counted {
        count_observed: true,
        needs_raw_map: false,
    };
    let counted_raw = NativeRcTier::Counted {
        count_observed: true,
        needs_raw_map: true,
    };
    let mk = |tier, pointee, drop_is_noop, ephemeral_weak, action| NativeRcOp {
        meta: rc_meta(
            Some(TypeId(10)),
            TypeId(1),
            tier,
            pointee,
            drop_is_noop,
            ephemeral_weak,
        ),
        action,
    };

    // Pure allocs (`ALLOCATES`, `Purity::Read`).
    for action in [
        NativeRcAction::New { val: v0 },
        NativeRcAction::NewCyclicAlloc,
        NativeRcAction::WeakNew,
    ] {
        let op = mk(counted, NativeRcPointeeShape::Sized, true, false, action);
        assert_eq!(op.effects(), OpEffects::ALLOCATES);
        assert_eq!(
            OpKind::NativeRc(Box::new(op.clone())).effects(),
            op.effects()
        );
        assert_eq!(op.effects().purity(), Purity::Read);
        assert!(!op.is_read_only());
        assert!(!op.may_panic_or_abort());
    }

    // Memory-reading allocs (`READS_MEM | ALLOCATES`).
    for (shape, action) in [
        (
            NativeRcPointeeShape::Slice { elem_ty: TypeId(1) },
            NativeRcAction::FromVec { vec: v0 },
        ),
        (
            NativeRcPointeeShape::Slice { elem_ty: TypeId(1) },
            NativeRcAction::FromSliceCopy { slice: v0 },
        ),
        (NativeRcPointeeShape::Str, NativeRcAction::FromStr { s: v0 }),
        (
            NativeRcPointeeShape::Str,
            NativeRcAction::FromString { s: v0 },
        ),
    ] {
        let op = mk(counted, shape, true, false, action);
        assert_eq!(op.effects(), OpEffects::READS_MEM | OpEffects::ALLOCATES);
        assert_eq!(op.effects().purity(), Purity::Read);
        assert!(!op.is_read_only());
    }

    // Unconditionally read-only borrows & queries (`READS_MEM`).
    for action in [
        NativeRcAction::Deref { recv: v0 },
        NativeRcAction::GetMutUnchecked { recv: v0 },
        NativeRcAction::StrongCount { recv: v0 },
        NativeRcAction::WeakCount { recv: v0 },
        NativeRcAction::IsUnique { recv: v0 },
        NativeRcAction::PtrEq {
            lhs: v0,
            rhs: v1,
            check_meta: false,
        },
        NativeRcAction::WeakStrongCount { recv: v0 },
        NativeRcAction::WeakWeakCount { recv: v0 },
        NativeRcAction::WeakPtrEq { lhs: v0, rhs: v1 },
        NativeRcAction::DowncastUnchecked {
            rc: v0,
            target_rc_ty: TypeId(10),
        },
    ] {
        assert!(action.is_read_only());
        let op = mk(counted, NativeRcPointeeShape::Sized, false, false, action);
        assert_eq!(op.effects(), OpEffects::READS_MEM);
        assert!(op.is_read_only());
        assert!(!op.may_panic_or_abort());
    }

    // AsPtr / IntoRaw / WeakAsPtr / WeakIntoRaw vary by needs_raw_map and Str/Dyn.
    for action in [
        NativeRcAction::AsPtr { recv: v0 },
        NativeRcAction::IntoRaw { rc: v0 },
        NativeRcAction::WeakAsPtr { recv: v0 },
        NativeRcAction::WeakIntoRaw { weak: v0 },
    ] {
        let plain = mk(
            counted,
            NativeRcPointeeShape::Sized,
            true,
            false,
            action.clone(),
        );
        assert_eq!(plain.effects(), OpEffects::READS_MEM);
        assert!(plain.is_read_only());

        let str_op = mk(
            counted,
            NativeRcPointeeShape::Str,
            true,
            false,
            action.clone(),
        );
        assert_eq!(
            str_op.effects(),
            OpEffects::READS_MEM | OpEffects::WRITES_MEM
        );
        assert!(!str_op.effects().required_when_unused());
        assert!(!str_op.is_read_only());

        let dyn_op = mk(
            counted,
            NativeRcPointeeShape::Dyn,
            true,
            false,
            action.clone(),
        );
        assert_eq!(
            dyn_op.effects(),
            OpEffects::READS_MEM | OpEffects::WRITES_MEM
        );
        assert!(!dyn_op.effects().required_when_unused());

        let raw_map = mk(
            counted_raw,
            NativeRcPointeeShape::Sized,
            true,
            false,
            action,
        );
        assert_eq!(
            raw_map.effects(),
            OpEffects::READS_MEM | OpEffects::WRITES_MEM | OpEffects::REQUIRED_WHEN_UNUSED
        );
    }
}

#[test]
fn native_rc_effects_retain_drop_ephemeral_and_abort() {
    let v0 = ValueId(0);
    let v1 = ValueId(1);
    let counted = NativeRcTier::Counted {
        count_observed: true,
        needs_raw_map: false,
    };
    let mk = |tier, drop_is_noop, ephemeral_weak, action| NativeRcOp {
        meta: rc_meta(
            Some(TypeId(10)),
            TypeId(1),
            tier,
            NativeRcPointeeShape::Sized,
            drop_is_noop,
            ephemeral_weak,
        ),
        action,
    };

    // CountFree Clone/Drop vs Counted Clone/Drop (noop vs unwinding).
    let free_clone = mk(
        NativeRcTier::CountFree,
        true,
        false,
        NativeRcAction::Clone { recv: v0 },
    );
    assert_eq!(free_clone.effects(), OpEffects::READS_MEM);
    assert!(free_clone.is_read_only());

    let counted_clone = mk(counted, true, false, NativeRcAction::Clone { recv: v0 });
    assert_eq!(
        counted_clone.effects(),
        OpEffects::READS_MEM | OpEffects::WRITES_MEM | OpEffects::REQUIRED_WHEN_UNUSED
    );
    assert!(!counted_clone.is_read_only());

    let free_drop = mk(
        NativeRcTier::CountFree,
        true,
        false,
        NativeRcAction::Drop { recv: v0 },
    );
    assert_eq!(free_drop.effects(), OpEffects::NONE);
    assert!(free_drop.is_read_only());
    assert!(!free_drop.may_panic_or_abort());

    let noop_drop = mk(counted, true, false, NativeRcAction::Drop { recv: v0 });
    assert_eq!(
        noop_drop.effects(),
        OpEffects::READS_MEM | OpEffects::WRITES_MEM | OpEffects::REQUIRED_WHEN_UNUSED
    );
    assert!(!noop_drop.may_unwind());
    assert!(!noop_drop.may_abort());

    let unwind_drop = mk(counted, false, false, NativeRcAction::Drop { recv: v0 });
    assert_eq!(unwind_drop.effects(), OpEffects::OPAQUE_CALL);
    assert!(unwind_drop.may_unwind());
    assert!(unwind_drop.may_abort());
    assert!(unwind_drop.may_panic_or_abort());

    // Ephemeral weak vs normal Downgrade / WeakDrop.
    let eph_down = mk(counted, true, true, NativeRcAction::Downgrade { recv: v0 });
    assert_eq!(eph_down.effects(), OpEffects::READS_MEM);
    assert!(eph_down.is_read_only());

    let norm_down = mk(counted, true, false, NativeRcAction::Downgrade { recv: v0 });
    assert_eq!(
        norm_down.effects(),
        OpEffects::READS_MEM | OpEffects::WRITES_MEM | OpEffects::REQUIRED_WHEN_UNUSED
    );

    let eph_wdrop = mk(counted, true, true, NativeRcAction::WeakDrop { recv: v0 });
    assert_eq!(eph_wdrop.effects(), OpEffects::NONE);
    assert!(eph_wdrop.is_read_only());

    let norm_wdrop = mk(counted, true, false, NativeRcAction::WeakDrop { recv: v0 });
    assert_eq!(
        norm_wdrop.effects(),
        OpEffects::READS_MEM | OpEffects::WRITES_MEM | OpEffects::REQUIRED_WHEN_UNUSED
    );

    // Mutating retain/transition ops.
    for action in [
        NativeRcAction::WeakClone { recv: v0 },
        NativeRcAction::WeakUpgrade { recv: v0 },
        NativeRcAction::TryTake { rc: v0 },
    ] {
        let op = mk(counted, true, false, action);
        assert_eq!(
            op.effects(),
            OpEffects::READS_MEM | OpEffects::WRITES_MEM | OpEffects::REQUIRED_WHEN_UNUSED
        );
    }
    for action in [
        NativeRcAction::NewCyclicInit { weak: v0, val: v1 },
        NativeRcAction::DetachWeak { recv: v0 },
    ] {
        let op = mk(counted, true, false, action);
        assert_eq!(
            op.effects(),
            OpEffects::READS_MEM
                | OpEffects::WRITES_MEM
                | OpEffects::ALLOCATES
                | OpEffects::REQUIRED_WHEN_UNUSED
        );
    }

    // Raw pointer aborting ops (`FromRaw`, `WeakFromRaw`, `IncStrong`, `DecStrong`).
    for action in [
        NativeRcAction::FromRaw { ptr: v0 },
        NativeRcAction::WeakFromRaw { ptr: v0 },
    ] {
        let op = mk(counted, true, false, action);
        assert_eq!(
            op.effects(),
            OpEffects::READS_MEM | OpEffects::MAY_ABORT | OpEffects::REQUIRED_WHEN_UNUSED
        );
        assert!(!op.effects().may_mutate_memory());
        assert!(!op.may_unwind());
        assert!(op.may_abort());
        assert!(op.may_panic_or_abort());
    }
    let inc = mk(counted, true, false, NativeRcAction::IncStrong { ptr: v0 });
    assert_eq!(
        inc.effects(),
        OpEffects::READS_MEM
            | OpEffects::WRITES_MEM
            | OpEffects::MAY_ABORT
            | OpEffects::REQUIRED_WHEN_UNUSED
    );
    assert!(!inc.may_unwind());
    assert!(inc.may_abort());

    let dec_noop = mk(counted, true, false, NativeRcAction::DecStrong { ptr: v0 });
    assert_eq!(
        dec_noop.effects(),
        OpEffects::READS_MEM
            | OpEffects::WRITES_MEM
            | OpEffects::MAY_ABORT
            | OpEffects::REQUIRED_WHEN_UNUSED
    );
    assert!(!dec_noop.may_unwind());
    assert!(dec_noop.may_abort());

    let dec_unwind = mk(counted, false, false, NativeRcAction::DecStrong { ptr: v0 });
    assert_eq!(dec_unwind.effects(), OpEffects::OPAQUE_CALL);
    assert!(dec_unwind.may_unwind());
    assert!(dec_unwind.may_abort());
}

#[test]
fn native_rc_verifier_accepts_counted_and_intrusive_ops() {
    let table = native_rc_test_type_table();
    const I32: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const USIZE: TypeId = TypeId(3);
    const PAIR: TypeId = TypeId(4);
    const RAW_PTR: TypeId = TypeId(5);
    const REF_I32: TypeId = TypeId(6);
    const RC_TY: TypeId = TypeId(10);
    const WEAK_TY: TypeId = TypeId(11);

    let rc_policy = CarrierPolicy::BASELINE.with(Carrier::NativeRc);
    let counted = NativeRcTier::Counted {
        count_observed: true,
        needs_raw_map: true,
    };
    let intrusive = NativeRcTier::Intrusive {
        count_observed: false,
        needs_raw_map: false,
    };

    // 1. Valid Counted lifecycle: New, Clone, Deref, StrongCount, WeakCount, IsUnique, PtrEq,
    //    Downgrade (ephemeral_weak), WeakDrop (ephemeral_weak), WeakUpgrade, IncStrong/DecStrong
    //    with handle_ty: None, and Drop.
    let counted_func = verify_single_block_func(vec![I32, RAW_PTR], BOOL, |b, p| {
        let meta = rc_meta(
            Some(RC_TY),
            I32,
            counted,
            NativeRcPointeeShape::Sized,
            false,
            false,
        );
        let rc = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta,
                action: NativeRcAction::New { val: p[0] },
            })),
            RC_TY,
            OriginId(0),
        );
        let rc2 = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta,
                action: NativeRcAction::Clone { recv: rc },
            })),
            RC_TY,
            OriginId(0),
        );
        let _deref = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta,
                action: NativeRcAction::Deref { recv: rc },
            })),
            REF_I32,
            OriginId(0),
        );
        let _sc = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta,
                action: NativeRcAction::StrongCount { recv: rc },
            })),
            USIZE,
            OriginId(0),
        );
        let _wc = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta,
                action: NativeRcAction::WeakCount { recv: rc },
            })),
            USIZE,
            OriginId(0),
        );
        let _uniq = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta,
                action: NativeRcAction::IsUnique { recv: rc },
            })),
            BOOL,
            OriginId(0),
        );
        let eq = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta,
                action: NativeRcAction::PtrEq {
                    lhs: rc,
                    rhs: rc2,
                    check_meta: false,
                },
            })),
            BOOL,
            OriginId(0),
        );
        let eph_meta = NativeRcMeta {
            ephemeral_weak: true,
            ..meta
        };
        let weak = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: eph_meta,
                action: NativeRcAction::Downgrade { recv: rc },
            })),
            WEAK_TY,
            OriginId(0),
        );
        let _up = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: NativeRcMeta {
                    handle_ty: Some(WEAK_TY),
                    ..meta
                },
                action: NativeRcAction::WeakUpgrade { recv: weak },
            })),
            RC_TY,
            OriginId(0),
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: NativeRcMeta {
                    handle_ty: Some(WEAK_TY),
                    ephemeral_weak: true,
                    ..meta
                },
                action: NativeRcAction::WeakDrop { recv: weak },
            })),
            OriginId(0),
        );
        let raw_meta = NativeRcMeta {
            handle_ty: None,
            ..meta
        };
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: raw_meta,
                action: NativeRcAction::IncStrong { ptr: p[1] },
            })),
            OriginId(0),
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: raw_meta,
                action: NativeRcAction::DecStrong { ptr: p[1] },
            })),
            OriginId(0),
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta,
                action: NativeRcAction::Drop { recv: rc },
            })),
            OriginId(0),
        );
        eq
    });
    counted_func
        .verify_carriers(&table, rc_policy)
        .expect("valid Counted NativeRc ops verify");

    // 2. Valid Intrusive ops (New, Deref, Drop) on Sized struct.
    let intrusive_func = verify_single_block_func(vec![PAIR], REF_I32, |b, p| {
        let meta = rc_meta(
            Some(RC_TY),
            PAIR,
            intrusive,
            NativeRcPointeeShape::Sized,
            true,
            false,
        );
        let rc = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta,
                action: NativeRcAction::New { val: p[0] },
            })),
            RC_TY,
            OriginId(0),
        );
        let d = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta,
                action: NativeRcAction::Deref { recv: rc },
            })),
            REF_I32,
            OriginId(0),
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta,
                action: NativeRcAction::Drop { recv: rc },
            })),
            OriginId(0),
        );
        d
    });
    intrusive_func
        .verify_carriers(&table, rc_policy)
        .expect("valid Intrusive NativeRc ops verify");
}

#[test]
fn native_rc_verifier_accepts_count_free_and_unsized_ops() {
    let table = native_rc_test_type_table();
    const I32: TypeId = TypeId(1);
    const REF_I32: TypeId = TypeId(6);
    const SLICE: TypeId = TypeId(7);
    const STR_TY: TypeId = TypeId(8);
    const DYN_TY: TypeId = TypeId(9);
    const RC_TY: TypeId = TypeId(10);
    const WEAK_TY: TypeId = TypeId(11);

    let rc_policy = CarrierPolicy::BASELINE.with(Carrier::NativeRc);
    let counted = NativeRcTier::Counted {
        count_observed: true,
        needs_raw_map: true,
    };

    // 1. Valid CountFree ops (New, Clone, Deref, Drop with drop_is_noop: true) committed via
    //    `VerifiedFunc::try_commit_carriers(CarrierCommit::allowing(Carrier::NativeRc))`.
    let baseline = verify_single_block_func(vec![I32], I32, |_, p| p[0]);
    let vf = baseline
        .into_verified::<PreAbi>(&table)
        .expect("baseline func verifies");
    let (vf, (), dirty) = vf
        .try_commit_carriers(&table, CarrierCommit::allowing(Carrier::NativeRc), |fm| {
            let meta = rc_meta(
                Some(RC_TY),
                I32,
                NativeRcTier::CountFree,
                NativeRcPointeeShape::Sized,
                true,
                false,
            );
            let rc = fm.push_value(RC_TY, Carrier::Baseline, OriginId(0));
            let rc2 = fm.push_value(RC_TY, Carrier::Baseline, OriginId(0));
            let deref = fm.push_value(REF_I32, Carrier::Baseline, OriginId(0));
            let ops = fm.plain_ops_mut(FuncBuilder::ENTRY);
            ops.push(Op::value(
                rc,
                OriginId(0),
                OpKind::NativeRc(Box::new(NativeRcOp {
                    meta,
                    action: NativeRcAction::New { val: ValueId(0) },
                })),
            ));
            ops.push(Op::value(
                rc2,
                OriginId(0),
                OpKind::NativeRc(Box::new(NativeRcOp {
                    meta,
                    action: NativeRcAction::Clone { recv: rc },
                })),
            ));
            ops.push(Op::value(
                deref,
                OriginId(0),
                OpKind::NativeRc(Box::new(NativeRcOp {
                    meta,
                    action: NativeRcAction::Deref { recv: rc2 },
                })),
            ));
            ops.push(Op::effect(
                OriginId(0),
                OpKind::NativeRc(Box::new(NativeRcOp {
                    meta,
                    action: NativeRcAction::Drop { recv: rc },
                })),
            ));
        })
        .expect("valid CountFree ops commit under CarrierCommit::allowing(Carrier::NativeRc)");
    assert!(dirty);
    assert!(vf.carrier_policy().allows(Carrier::NativeRc));

    // 2. Valid Slice, Str, and Dyn ops (plus WeakNew on Slice/Str).
    let unsized_func = verify_single_block_func(vec![RC_TY], RC_TY, |b, p| {
        let slice_meta = rc_meta(
            Some(RC_TY),
            SLICE,
            counted,
            NativeRcPointeeShape::Slice { elem_ty: I32 },
            true,
            false,
        );
        let str_meta = rc_meta(
            Some(RC_TY),
            STR_TY,
            counted,
            NativeRcPointeeShape::Str,
            true,
            false,
        );
        let dyn_meta = rc_meta(
            Some(RC_TY),
            DYN_TY,
            counted,
            NativeRcPointeeShape::Dyn,
            false,
            false,
        );
        let _s1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: slice_meta,
                action: NativeRcAction::FromVec { vec: p[0] },
            })),
            RC_TY,
            OriginId(0),
        );
        let _s2 = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: slice_meta,
                action: NativeRcAction::FromSliceCopy { slice: p[0] },
            })),
            RC_TY,
            OriginId(0),
        );
        let _st1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: str_meta,
                action: NativeRcAction::FromStr { s: p[0] },
            })),
            RC_TY,
            OriginId(0),
        );
        let _st2 = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: str_meta,
                action: NativeRcAction::FromString { s: p[0] },
            })),
            RC_TY,
            OriginId(0),
        );
        for wn_meta in [slice_meta, str_meta] {
            let _w = b.op(
                FuncBuilder::ENTRY,
                OpKind::NativeRc(Box::new(NativeRcOp {
                    meta: wn_meta,
                    action: NativeRcAction::WeakNew,
                })),
                WEAK_TY,
                OriginId(0),
            );
        }
        b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: dyn_meta,
                action: NativeRcAction::DowncastUnchecked {
                    rc: p[0],
                    target_rc_ty: RC_TY,
                },
            })),
            RC_TY,
            OriginId(0),
        )
    });
    unsized_func
        .verify_carriers(&table, rc_policy)
        .expect("valid Slice/Str/Dyn NativeRc ops verify");
}

#[test]
fn native_rc_verifier_rejects_baseline_policy_and_count_free_violations() {
    let table = native_rc_test_type_table();
    const I32: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const USIZE: TypeId = TypeId(3);
    const RAW_PTR: TypeId = TypeId(5);
    const RC_TY: TypeId = TypeId(10);
    const WEAK_TY: TypeId = TypeId(11);

    let rc_policy = CarrierPolicy::BASELINE.with(Carrier::NativeRc);
    let counted = NativeRcTier::Counted {
        count_observed: true,
        needs_raw_map: false,
    };

    // 1. OpKind::NativeRc rejected under CarrierPolicy::BASELINE (reachable and unreachable).
    let base_meta = rc_meta(
        Some(RC_TY),
        I32,
        counted,
        NativeRcPointeeShape::Sized,
        true,
        false,
    );
    let reachable_rc = verify_single_block_func(vec![I32], RC_TY, |b, p| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: base_meta,
                action: NativeRcAction::New { val: p[0] },
            })),
            RC_TY,
            OriginId(0),
        )
    });
    let err = reachable_rc
        .verify(&table)
        .expect_err("NativeRc must fail under CarrierPolicy::BASELINE");
    assert!(err.message.contains("Carrier::NativeRc"), "{err}");
    reachable_rc
        .verify_carriers(&table, rc_policy)
        .expect("same func passes with Carrier::NativeRc");

    {
        let sig = Signature {
            arguments: vec![I32],
            result: I32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 505,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(item, sig);
        let p0 = b.param(I32, OriginId(0));
        let dead = b.block();
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p0)));
        let _dead_rc = b.op(
            dead,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: base_meta,
                action: NativeRcAction::New { val: p0 },
            })),
            RC_TY,
            OriginId(0),
        );
        b.terminate(dead, RTerm::Return(Some(p0)));
        let err = b
            .finish()
            .verify(&table)
            .expect_err("unreachable NativeRc must also fail under CarrierPolicy::BASELINE");
        assert!(err.message.contains("Carrier::NativeRc"), "{err}");
    }

    // 2. CountFree rejects forbidden actions, drop_is_noop: false, and ephemeral_weak: true.
    let free_meta = rc_meta(
        Some(RC_TY),
        I32,
        NativeRcTier::CountFree,
        NativeRcPointeeShape::Sized,
        true,
        false,
    );
    let check_free_rejected = |action: NativeRcAction, res_ty: Option<TypeId>| {
        let f = verify_single_block_func(vec![RC_TY, RAW_PTR, I32], I32, |b, p| {
            let op_kind = OpKind::NativeRc(Box::new(NativeRcOp {
                meta: free_meta,
                action,
            }));
            if let Some(ty) = res_ty {
                let _ = b.op(FuncBuilder::ENTRY, op_kind, ty, OriginId(0));
            } else {
                b.effect(FuncBuilder::ENTRY, op_kind, OriginId(0));
            }
            p[2]
        });
        let err = f
            .verify_carriers(&table, rc_policy)
            .expect_err("forbidden CountFree action must fail");
        assert!(err.message.contains("CountFree"), "{err}");
    };
    let v_rc = ValueId(0);
    let v_ptr = ValueId(1);
    let v_i32 = ValueId(2);
    check_free_rejected(NativeRcAction::StrongCount { recv: v_rc }, Some(USIZE));
    check_free_rejected(NativeRcAction::WeakCount { recv: v_rc }, Some(USIZE));
    check_free_rejected(NativeRcAction::IsUnique { recv: v_rc }, Some(BOOL));
    check_free_rejected(NativeRcAction::Downgrade { recv: v_rc }, Some(WEAK_TY));
    check_free_rejected(NativeRcAction::DetachWeak { recv: v_rc }, None);
    check_free_rejected(NativeRcAction::GetMutUnchecked { recv: v_rc }, Some(RC_TY));
    check_free_rejected(NativeRcAction::TryTake { rc: v_rc }, Some(RC_TY));
    check_free_rejected(NativeRcAction::FromRaw { ptr: v_ptr }, Some(RC_TY));
    check_free_rejected(NativeRcAction::IncStrong { ptr: v_ptr }, None);
    check_free_rejected(NativeRcAction::DecStrong { ptr: v_ptr }, None);
    check_free_rejected(NativeRcAction::NewCyclicAlloc, Some(WEAK_TY));
    check_free_rejected(
        NativeRcAction::NewCyclicInit {
            weak: v_rc,
            val: v_i32,
        },
        Some(RC_TY),
    );
    check_free_rejected(NativeRcAction::WeakNew, Some(WEAK_TY));
    check_free_rejected(NativeRcAction::WeakClone { recv: v_rc }, Some(WEAK_TY));
    check_free_rejected(NativeRcAction::WeakDrop { recv: v_rc }, None);
    check_free_rejected(NativeRcAction::WeakUpgrade { recv: v_rc }, Some(RC_TY));
    check_free_rejected(NativeRcAction::WeakStrongCount { recv: v_rc }, Some(USIZE));
    check_free_rejected(NativeRcAction::WeakWeakCount { recv: v_rc }, Some(USIZE));
    check_free_rejected(
        NativeRcAction::WeakPtrEq {
            lhs: v_rc,
            rhs: v_rc,
        },
        Some(BOOL),
    );
    check_free_rejected(NativeRcAction::WeakAsPtr { recv: v_rc }, Some(RAW_PTR));
    check_free_rejected(NativeRcAction::WeakIntoRaw { weak: v_rc }, Some(RAW_PTR));
    check_free_rejected(NativeRcAction::WeakFromRaw { ptr: v_ptr }, Some(WEAK_TY));

    let free_non_noop = verify_single_block_func(vec![I32], RC_TY, |b, p| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: NativeRcMeta {
                    drop_is_noop: false,
                    ..free_meta
                },
                action: NativeRcAction::New { val: p[0] },
            })),
            RC_TY,
            OriginId(0),
        )
    });
    assert!(free_non_noop
        .verify_carriers(&table, rc_policy)
        .expect_err("CountFree with drop_is_noop: false must fail")
        .message
        .contains("drop_is_noop"));

    let free_eph = verify_single_block_func(vec![I32], RC_TY, |b, p| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: NativeRcMeta {
                    ephemeral_weak: true,
                    ..free_meta
                },
                action: NativeRcAction::New { val: p[0] },
            })),
            RC_TY,
            OriginId(0),
        )
    });
    assert!(free_eph
        .verify_carriers(&table, rc_policy)
        .expect_err("CountFree with ephemeral_weak: true must fail")
        .message
        .contains("ephemeral_weak"));
}

#[test]
fn native_rc_verifier_rejects_intrusive_and_ephemeral_violations() {
    let table = native_rc_test_type_table();
    const I32: TypeId = TypeId(1);
    const SLICE: TypeId = TypeId(7);
    const STR_TY: TypeId = TypeId(8);
    const DYN_TY: TypeId = TypeId(9);
    const RC_TY: TypeId = TypeId(10);

    let rc_policy = CarrierPolicy::BASELINE.with(Carrier::NativeRc);
    let counted = NativeRcTier::Counted {
        count_observed: true,
        needs_raw_map: false,
    };
    let intrusive = NativeRcTier::Intrusive {
        count_observed: true,
        needs_raw_map: false,
    };
    let v_rc = ValueId(0);

    // 1. Intrusive rejects GetMutUnchecked, DetachWeak, DowncastUnchecked, and non-Sized pointees.
    let intr_meta = rc_meta(
        Some(RC_TY),
        I32,
        intrusive,
        NativeRcPointeeShape::Sized,
        true,
        false,
    );
    for (action, res_ty) in [
        (NativeRcAction::GetMutUnchecked { recv: v_rc }, Some(RC_TY)),
        (NativeRcAction::DetachWeak { recv: v_rc }, None),
        (
            NativeRcAction::DowncastUnchecked {
                rc: v_rc,
                target_rc_ty: RC_TY,
            },
            Some(RC_TY),
        ),
    ] {
        let f = verify_single_block_func(vec![RC_TY], RC_TY, |b, p| {
            let op_kind = OpKind::NativeRc(Box::new(NativeRcOp {
                meta: intr_meta,
                action,
            }));
            if let Some(ty) = res_ty {
                let _ = b.op(FuncBuilder::ENTRY, op_kind, ty, OriginId(0));
            } else {
                b.effect(FuncBuilder::ENTRY, op_kind, OriginId(0));
            }
            p[0]
        });
        assert!(f
            .verify_carriers(&table, rc_policy)
            .expect_err("forbidden Intrusive action must fail")
            .message
            .contains("Intrusive"));
    }
    for (pointee_ty, shape) in [
        (SLICE, NativeRcPointeeShape::Slice { elem_ty: I32 }),
        (STR_TY, NativeRcPointeeShape::Str),
        (DYN_TY, NativeRcPointeeShape::Dyn),
    ] {
        let f = verify_single_block_func(vec![RC_TY], RC_TY, |b, p| {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::NativeRc(Box::new(NativeRcOp {
                    meta: rc_meta(Some(RC_TY), pointee_ty, intrusive, shape, true, false),
                    action: NativeRcAction::Clone { recv: p[0] },
                })),
                RC_TY,
                OriginId(0),
            )
        });
        assert!(f
            .verify_carriers(&table, rc_policy)
            .expect_err("Intrusive with non-Sized pointee must fail")
            .message
            .contains("Intrusive"));
    }

    // 2. ephemeral_weak: true rejected on New, Clone, WeakUpgrade.
    let eph_meta = rc_meta(
        Some(RC_TY),
        I32,
        counted,
        NativeRcPointeeShape::Sized,
        true,
        true,
    );
    for action in [
        NativeRcAction::New { val: ValueId(0) },
        NativeRcAction::Clone { recv: ValueId(0) },
        NativeRcAction::WeakUpgrade { recv: ValueId(0) },
    ] {
        let f = verify_single_block_func(vec![RC_TY], RC_TY, |b, _| {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::NativeRc(Box::new(NativeRcOp {
                    meta: eph_meta,
                    action,
                })),
                RC_TY,
                OriginId(0),
            )
        });
        assert!(f
            .verify_carriers(&table, rc_policy)
            .expect_err("ephemeral_weak on non-Downgrade/WeakDrop must fail")
            .message
            .contains("ephemeral_weak"));
    }
}

#[test]
fn native_rc_verifier_rejects_pointee_shape_and_missing_type_violations() {
    let table = native_rc_test_type_table();
    const I32: TypeId = TypeId(1);
    const SLICE: TypeId = TypeId(7);
    const STR_TY: TypeId = TypeId(8);
    const DYN_TY: TypeId = TypeId(9);
    const RC_TY: TypeId = TypeId(10);
    const WEAK_TY: TypeId = TypeId(11);

    let rc_policy = CarrierPolicy::BASELINE.with(Carrier::NativeRc);
    let counted = NativeRcTier::Counted {
        count_observed: true,
        needs_raw_map: false,
    };

    // 1. Pointee shape mismatches rejected.
    let shape_cases = [
        (
            NativeRcPointeeShape::Sized,
            I32,
            NativeRcAction::FromStr { s: ValueId(0) },
            RC_TY,
        ),
        (
            NativeRcPointeeShape::Sized,
            I32,
            NativeRcAction::FromString { s: ValueId(0) },
            RC_TY,
        ),
        (
            NativeRcPointeeShape::Sized,
            I32,
            NativeRcAction::FromVec { vec: ValueId(0) },
            RC_TY,
        ),
        (
            NativeRcPointeeShape::Sized,
            I32,
            NativeRcAction::FromSliceCopy { slice: ValueId(0) },
            RC_TY,
        ),
        (
            NativeRcPointeeShape::Str,
            STR_TY,
            NativeRcAction::New { val: ValueId(0) },
            RC_TY,
        ),
        (
            NativeRcPointeeShape::Slice { elem_ty: I32 },
            SLICE,
            NativeRcAction::TryTake { rc: ValueId(0) },
            RC_TY,
        ),
        (
            NativeRcPointeeShape::Dyn,
            DYN_TY,
            NativeRcAction::NewCyclicAlloc,
            WEAK_TY,
        ),
        (
            NativeRcPointeeShape::Sized,
            I32,
            NativeRcAction::DowncastUnchecked {
                rc: ValueId(0),
                target_rc_ty: RC_TY,
            },
            RC_TY,
        ),
        (
            NativeRcPointeeShape::Dyn,
            DYN_TY,
            NativeRcAction::WeakNew,
            WEAK_TY,
        ),
    ];
    for (shape, pointee_ty, action, res_ty) in shape_cases {
        let f = verify_single_block_func(vec![RC_TY], res_ty, |b, _| {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::NativeRc(Box::new(NativeRcOp {
                    meta: rc_meta(Some(RC_TY), pointee_ty, counted, shape, true, false),
                    action,
                })),
                res_ty,
                OriginId(0),
            )
        });
        assert!(
            f.verify_carriers(&table, rc_policy).is_err(),
            "pointee shape mismatch must fail"
        );
    }

    // 2. Missing embedded TypeIds (handle_ty, pointee_ty, elem_ty, target_rc_ty) rejected.
    for op in [
        NativeRcOp {
            meta: rc_meta(
                Some(TypeId(999)),
                I32,
                counted,
                NativeRcPointeeShape::Sized,
                true,
                false,
            ),
            action: NativeRcAction::New { val: ValueId(0) },
        },
        NativeRcOp {
            meta: rc_meta(
                Some(RC_TY),
                TypeId(999),
                counted,
                NativeRcPointeeShape::Sized,
                true,
                false,
            ),
            action: NativeRcAction::New { val: ValueId(0) },
        },
        NativeRcOp {
            meta: rc_meta(
                Some(RC_TY),
                SLICE,
                counted,
                NativeRcPointeeShape::Slice {
                    elem_ty: TypeId(999),
                },
                true,
                false,
            ),
            action: NativeRcAction::FromVec { vec: ValueId(0) },
        },
        NativeRcOp {
            meta: rc_meta(
                Some(RC_TY),
                DYN_TY,
                counted,
                NativeRcPointeeShape::Dyn,
                false,
                false,
            ),
            action: NativeRcAction::DowncastUnchecked {
                rc: ValueId(0),
                target_rc_ty: TypeId(999),
            },
        },
    ] {
        let f = verify_single_block_func(vec![RC_TY], RC_TY, |b, _| {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::NativeRc(Box::new(op)),
                RC_TY,
                OriginId(0),
            )
        });
        assert!(f.verify_carriers(&table, rc_policy).is_err());
    }
}

#[test]
fn native_rc_verifier_rejects_handle_raw_ptr_arity_and_result_type_violations() {
    let table = native_rc_test_type_table();
    const I32: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const USIZE: TypeId = TypeId(3);
    const REF_I32: TypeId = TypeId(6);
    const RC_TY: TypeId = TypeId(10);

    let rc_policy = CarrierPolicy::BASELINE.with(Carrier::NativeRc);
    let counted = NativeRcTier::Counted {
        count_observed: true,
        needs_raw_map: false,
    };

    // 1. Missing handle_ty on non-IncStrong/DecStrong action rejected, and non-raw-ptr operand
    //    on IncStrong/DecStrong rejected.
    let missing_handle = verify_single_block_func(vec![I32], RC_TY, |b, p| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: rc_meta(None, I32, counted, NativeRcPointeeShape::Sized, true, false),
                action: NativeRcAction::New { val: p[0] },
            })),
            RC_TY,
            OriginId(0),
        )
    });
    assert!(missing_handle
        .verify_carriers(&table, rc_policy)
        .expect_err("New with handle_ty: None must fail")
        .message
        .contains("handle_ty"));

    for bad_ptr_ty in [I32, REF_I32] {
        for make_action in [
            |ptr| NativeRcAction::IncStrong { ptr },
            |ptr| NativeRcAction::DecStrong { ptr },
        ] {
            let f = verify_single_block_func(vec![bad_ptr_ty], bad_ptr_ty, |b, p| {
                b.effect(
                    FuncBuilder::ENTRY,
                    OpKind::NativeRc(Box::new(NativeRcOp {
                        meta: rc_meta(None, I32, counted, NativeRcPointeeShape::Sized, true, false),
                        action: make_action(p[0]),
                    })),
                    OriginId(0),
                );
                p[0]
            });
            assert!(f
                .verify_carriers(&table, rc_policy)
                .expect_err("IncStrong/DecStrong with non-raw-ptr operand must fail")
                .message
                .contains("non-raw-pointer"));
        }
    }

    // 2. Result arity mismatches rejected (Drop with Some(res), New with None).
    let sized_meta = rc_meta(
        Some(RC_TY),
        I32,
        counted,
        NativeRcPointeeShape::Sized,
        true,
        false,
    );
    let drop_with_result = verify_single_block_func(vec![RC_TY], RC_TY, |b, p| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: sized_meta,
                action: NativeRcAction::Drop { recv: p[0] },
            })),
            RC_TY,
            OriginId(0),
        )
    });
    assert!(drop_with_result
        .verify_carriers(&table, rc_policy)
        .expect_err("Drop with result must fail")
        .message
        .contains("cannot define a value"));

    let new_without_result = verify_single_block_func(vec![I32], I32, |b, p| {
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: sized_meta,
                action: NativeRcAction::New { val: p[0] },
            })),
            OriginId(0),
        );
        p[0]
    });
    assert!(new_without_result
        .verify_carriers(&table, rc_policy)
        .expect_err("New without result must fail")
        .message
        .contains("must define a value"));

    // 3. Result type mismatches rejected (StrongCount with Bool/I32; IsUnique/PtrEq with U32).
    for (action, bad_ty) in [
        (NativeRcAction::StrongCount { recv: ValueId(0) }, BOOL),
        (NativeRcAction::StrongCount { recv: ValueId(0) }, I32),
        (NativeRcAction::WeakCount { recv: ValueId(0) }, BOOL),
        (NativeRcAction::WeakStrongCount { recv: ValueId(0) }, I32),
        (NativeRcAction::WeakWeakCount { recv: ValueId(0) }, BOOL),
        (NativeRcAction::IsUnique { recv: ValueId(0) }, USIZE),
        (
            NativeRcAction::PtrEq {
                lhs: ValueId(0),
                rhs: ValueId(0),
                check_meta: false,
            },
            USIZE,
        ),
        (
            NativeRcAction::WeakPtrEq {
                lhs: ValueId(0),
                rhs: ValueId(0),
            },
            USIZE,
        ),
    ] {
        let f = verify_single_block_func(vec![RC_TY], bad_ty, |b, _| {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::NativeRc(Box::new(NativeRcOp {
                    meta: sized_meta,
                    action,
                })),
                bad_ty,
                OriginId(0),
            )
        });
        assert!(
            f.verify_carriers(&table, rc_policy).is_err(),
            "wrong result type must fail"
        );
    }
}

#[test]
fn native_vec_verifier_enforces_carrier_storage_operands_results_and_invoke_unwind() {
    use std::num::NonZeroU64;

    use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use mires_object::jir::types::{JsFacts, JsShape, LayoutFacts, PointerForm, TypeDescriptor};

    use super::{
        BlockTarget, CallLikeThrowingOpKind, InvokeOp, NativeVecAction, NativeVecArrayMode,
        NativeVecMeta, NativeVecOp, NativeVecStorage, TypedArrayKind,
    };

    let mut table = native_rc_test_type_table();
    const UNIT: TypeId = TypeId(0);
    const I32: TypeId = TypeId(1);
    const USIZE: TypeId = TypeId(3);
    let vec_ty = TypeId(400);
    let ref_vec_ty = TypeId(401);
    let u16_ty = TypeId(402);
    let vec_u16_ty = TypeId(403);
    let vec_zst_ty = TypeId(404);
    let arr_ty = TypeId(405);

    table.insert(TypeDescriptor {
        id: UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, NonZeroU64::new(1).unwrap()),
        js: JsFacts::plain(UNIT),
    });
    table.insert(TypeDescriptor {
        id: u16_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W16,
        },
        layout: LayoutFacts::sized(2, NonZeroU64::new(2).unwrap()),
        js: JsFacts::plain(u16_ty),
    });
    for id in [vec_ty, vec_u16_ty, vec_zst_ty] {
        let mut js = JsFacts::plain(id);
        js.is_indirect = true;
        table.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Tuple(vec![USIZE]),
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
            js,
        });
    }
    let mut ref_js = JsFacts::plain(ref_vec_ty);
    ref_js.shape = JsShape::Pointer(PointerForm::Thin);
    table.insert(TypeDescriptor {
        id: ref_vec_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: vec_ty,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: ref_js,
    });
    let mut arr_js = JsFacts::plain(arr_ty);
    arr_js.is_indirect = true;
    table.insert(TypeDescriptor {
        id: arr_ty,
        name: None,
        kind: TypeKind::Array {
            element: I32,
            length: 2,
        },
        layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
        js: arr_js,
    });

    let vec_policy = CarrierPolicy::BASELINE.with(Carrier::NativeVec);
    let i32_meta = NativeVecMeta {
        vec_ty,
        elem_ty: I32,
        storage: NativeVecStorage::TypedArray(TypedArrayKind::I32),
        drop_is_noop: true,
    };

    // 1. Valid plain NativeVec::Len accepted under Carrier::NativeVec, rejected under BASELINE.
    let len_func = verify_single_block_func(vec![ref_vec_ty], USIZE, |b, _| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeVec(Box::new(NativeVecOp {
                meta: i32_meta,
                action: NativeVecAction::Len { vec: ValueId(0) },
            })),
            USIZE,
            OriginId(0),
        )
    });
    assert!(len_func.verify(&table).is_err());
    assert!(len_func.verify_carriers(&table, vec_policy).is_ok());

    // 2. ZST mismatch rejected both directions; Utf16Str on non-u16 rejected.
    let zst_bad = verify_single_block_func(vec![], vec_ty, |b, _| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeVec(Box::new(NativeVecOp {
                meta: NativeVecMeta {
                    vec_ty,
                    elem_ty: I32,
                    storage: NativeVecStorage::Zst,
                    drop_is_noop: true,
                },
                action: NativeVecAction::New,
            })),
            vec_ty,
            OriginId(0),
        )
    });
    assert!(zst_bad.verify_carriers(&table, vec_policy).is_err());

    let non_zst_on_unit = verify_single_block_func(vec![], vec_zst_ty, |b, _| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeVec(Box::new(NativeVecOp {
                meta: NativeVecMeta {
                    vec_ty: vec_zst_ty,
                    elem_ty: UNIT,
                    storage: NativeVecStorage::JsArray {
                        mode: NativeVecArrayMode::Bare,
                        tracked: false,
                        needs_drop: false,
                    },
                    drop_is_noop: true,
                },
                action: NativeVecAction::New,
            })),
            vec_zst_ty,
            OriginId(0),
        )
    });
    assert!(non_zst_on_unit.verify_carriers(&table, vec_policy).is_err());

    let utf16_bad = verify_single_block_func(vec![], vec_ty, |b, _| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeVec(Box::new(NativeVecOp {
                meta: NativeVecMeta {
                    vec_ty,
                    elem_ty: I32,
                    storage: NativeVecStorage::Utf16Str,
                    drop_is_noop: true,
                },
                action: NativeVecAction::New,
            })),
            vec_ty,
            OriginId(0),
        )
    });
    assert!(utf16_bad.verify_carriers(&table, vec_policy).is_err());

    // 3. Throwing Invoke(NativeVec::Push) accepted under Carrier::NativeVec, rejected for
    //    infallible Clear(drop_is_noop=true) or missing Carrier::NativeVec.
    let build_invoke = |nv: NativeVecOp| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 77,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![ref_vec_ty, I32],
                result: UNIT,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let _p_vec = b.param(ref_vec_ty, OriginId(0));
        let _p_elem = b.param(I32, OriginId(0));
        let normal = b.block();
        let unwind = b.block();
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Invoke {
                op: Box::new(InvokeOp::call_like(
                    None,
                    OriginId(0),
                    CallLikeThrowingOpKind::NativeVec(Box::new(nv)),
                )),
                normal: BlockTarget::bare(normal),
                unwind: BlockTarget::bare(unwind),
            },
        );
        let u = b.op(normal, OpKind::Const(ConstTree::Unit), UNIT, OriginId(0));
        b.terminate(normal, RTerm::Return(Some(u)));
        b.terminate(unwind, RTerm::Throw(None));
        b.finish()
    };

    let push_invoke = build_invoke(NativeVecOp {
        meta: i32_meta,
        action: NativeVecAction::Push {
            vec: ValueId(0),
            elem: ValueId(1),
        },
    });
    assert!(push_invoke.verify(&table).is_err());
    assert!(push_invoke.verify_carriers(&table, vec_policy).is_ok());

    let clear_noop_invoke = build_invoke(NativeVecOp {
        meta: i32_meta,
        action: NativeVecAction::Clear { vec: ValueId(0) },
    });
    assert!(
        clear_noop_invoke
            .verify_carriers(&table, vec_policy)
            .is_err(),
        "infallible Clear(drop_is_noop=true) must be rejected inside RTerm::Invoke"
    );

    let clear_drop_invoke = build_invoke(NativeVecOp {
        meta: NativeVecMeta {
            drop_is_noop: false,
            ..i32_meta
        },
        action: NativeVecAction::Clear { vec: ValueId(0) },
    });
    assert!(
        clear_drop_invoke
            .verify_carriers(&table, vec_policy)
            .is_ok(),
        "Clear(drop_is_noop=false) may unwind and is valid inside RTerm::Invoke"
    );
}

#[test]
fn native_vec_effects_and_may_unwind_agree_across_all_actions() {
    use super::{NativeVecAction, NativeVecMeta, NativeVecOp, NativeVecStorage, TypedArrayKind};

    const I32: TypeId = TypeId(1);
    let vec_ty = TypeId(400);
    let i32_meta = NativeVecMeta {
        vec_ty,
        elem_ty: I32,
        storage: NativeVecStorage::TypedArray(TypedArrayKind::I32),
        drop_is_noop: true,
    };

    // Consistency between `NativeVecOp::may_unwind` and `NativeVecOp::effects().may_unwind()`.
    let all_actions = [
        NativeVecAction::New,
        NativeVecAction::WithCapacity { cap: ValueId(0) },
        NativeVecAction::FromElemZeroed { len: ValueId(0) },
        NativeVecAction::FromArray { array: ValueId(0) },
        NativeVecAction::FromRawParts {
            ptr: ValueId(0),
            len: ValueId(1),
            cap: ValueId(2),
        },
        NativeVecAction::Clone { vec: ValueId(0) },
        NativeVecAction::FromElem {
            elem: ValueId(0),
            len: ValueId(1),
        },
        NativeVecAction::SliceToVec { slice: ValueId(0) },
        NativeVecAction::SplitOff {
            vec: ValueId(0),
            at: ValueId(1),
        },
        NativeVecAction::Len { vec: ValueId(0) },
        NativeVecAction::IsEmpty { vec: ValueId(0) },
        NativeVecAction::Capacity { vec: ValueId(0) },
        NativeVecAction::AsPtr { vec: ValueId(0) },
        NativeVecAction::AsMutPtr { vec: ValueId(0) },
        NativeVecAction::AsSlice { vec: ValueId(0) },
        NativeVecAction::AsMutSlice { vec: ValueId(0) },
        NativeVecAction::TryReserve {
            vec: ValueId(0),
            used_len: ValueId(1),
            additional: ValueId(2),
        },
        NativeVecAction::TryReserveExact {
            vec: ValueId(0),
            used_len: ValueId(1),
            additional: ValueId(2),
        },
        NativeVecAction::ShrinkTo {
            vec: ValueId(0),
            target_cap: ValueId(1),
        },
        NativeVecAction::TryShrinkTo {
            vec: ValueId(0),
            target_cap: ValueId(1),
        },
        NativeVecAction::ShrinkToFit { vec: ValueId(0) },
        NativeVecAction::Pop { vec: ValueId(0) },
        NativeVecAction::IntoBoxedSlice { vec: ValueId(0) },
        NativeVecAction::Reserve {
            vec: ValueId(0),
            used_len: ValueId(1),
            additional: ValueId(2),
        },
        NativeVecAction::ReserveExact {
            vec: ValueId(0),
            used_len: ValueId(1),
            additional: ValueId(2),
        },
        NativeVecAction::GrowOne { vec: ValueId(0) },
        NativeVecAction::Push {
            vec: ValueId(0),
            elem: ValueId(1),
        },
        NativeVecAction::PushMut {
            vec: ValueId(0),
            elem: ValueId(1),
        },
        NativeVecAction::Remove {
            vec: ValueId(0),
            index: ValueId(1),
        },
        NativeVecAction::SwapRemove {
            vec: ValueId(0),
            index: ValueId(1),
        },
        NativeVecAction::Append {
            dst: ValueId(0),
            src: ValueId(1),
        },
        NativeVecAction::ExtendFromSlice {
            vec: ValueId(0),
            slice: ValueId(1),
        },
        NativeVecAction::Clear { vec: ValueId(0) },
        NativeVecAction::Truncate {
            vec: ValueId(0),
            new_len: ValueId(1),
        },
        NativeVecAction::Insert {
            vec: ValueId(0),
            index: ValueId(1),
            elem: ValueId(2),
        },
        NativeVecAction::Resize {
            vec: ValueId(0),
            new_len: ValueId(1),
            fill: ValueId(2),
        },
    ];
    for drop_is_noop in [true, false] {
        let meta = NativeVecMeta {
            drop_is_noop,
            ..i32_meta
        };
        for action in all_actions {
            let op = NativeVecOp { meta, action };
            assert_eq!(
                op.may_unwind(),
                op.effects().may_unwind(),
                "may_unwind mismatch for {} (drop_is_noop={drop_is_noop})",
                op.op_name()
            );
        }
    }
}

#[test]
fn soa_vec_verifier_enforces_carrier_meta_operands_and_invoke_unwind() {
    use std::num::NonZeroU64;

    use mires_object::jir::types::{JsFacts, LayoutFacts, PointerForm, TypeDescriptor};

    use super::{
        BlockTarget, CallLikeThrowingOpKind, InvokeOp, SoaVecAction, SoaVecMeta, SoaVecOp,
    };

    let mut table = native_rc_test_type_table();
    const UNIT: TypeId = TypeId(0);
    const I32: TypeId = TypeId(1);
    const USIZE: TypeId = TypeId(3);
    let pair_ty = TypeId(500);
    let vec_ty = TypeId(501);
    let ref_vec_ty = TypeId(502);
    let ref_pair_ty = TypeId(503);

    table.insert(TypeDescriptor {
        id: UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, NonZeroU64::new(1).unwrap()),
        js: JsFacts::plain(UNIT),
    });
    let mut pair_js = JsFacts::plain(pair_ty);
    pair_js.is_indirect = true;
    table.insert(TypeDescriptor {
        id: pair_ty,
        name: None,
        kind: TypeKind::Tuple(vec![I32, I32]),
        layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
        js: pair_js,
    });
    let mut vec_js = JsFacts::plain(vec_ty);
    vec_js.is_indirect = true;
    table.insert(TypeDescriptor {
        id: vec_ty,
        name: None,
        kind: TypeKind::Tuple(vec![USIZE]),
        layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
        js: vec_js,
    });
    let mut ref_vec_js = JsFacts::plain(ref_vec_ty);
    ref_vec_js.shape = JsShape::Pointer(PointerForm::Thin);
    table.insert(TypeDescriptor {
        id: ref_vec_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: vec_ty,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: ref_vec_js,
    });
    let mut ref_pair_js = JsFacts::plain(ref_pair_ty);
    ref_pair_js.shape = JsShape::Pointer(PointerForm::Thin);
    table.insert(TypeDescriptor {
        id: ref_pair_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: pair_ty,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: ref_pair_js,
    });

    let soa_policy = CarrierPolicy::BASELINE.with(Carrier::SoaVec);
    let vec_meta = SoaVecMeta {
        vec_ty: Some(vec_ty),
        elem_ty: pair_ty,
        has_js_ref_cols: false,
    };
    let slice_meta = SoaVecMeta {
        vec_ty: None,
        elem_ty: pair_ty,
        has_js_ref_cols: false,
    };

    // 1. Valid plain SoaVec::Capacity accepted under Carrier::SoaVec, rejected under BASELINE
    //    and under Carrier::NativeVec alone.
    let cap_func = verify_single_block_func(vec![ref_vec_ty], USIZE, |b, _| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::SoaVec(Box::new(SoaVecOp {
                meta: vec_meta,
                action: SoaVecAction::Capacity { vec: ValueId(0) },
            })),
            USIZE,
            OriginId(0),
        )
    });
    assert!(cap_func.verify(&table).is_err());
    assert!(cap_func
        .verify_carriers(&table, CarrierPolicy::BASELINE.with(Carrier::NativeVec))
        .is_err());
    assert!(cap_func.verify_carriers(&table, soa_policy).is_ok());

    // 2. ZST elem_ty rejected; vec_ty presence mismatch rejected both ways.
    let zst_bad = verify_single_block_func(vec![], vec_ty, |b, _| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::SoaVec(Box::new(SoaVecOp {
                meta: SoaVecMeta {
                    vec_ty: Some(vec_ty),
                    elem_ty: UNIT,
                    has_js_ref_cols: false,
                },
                action: SoaVecAction::New,
            })),
            vec_ty,
            OriginId(0),
        )
    });
    assert!(zst_bad.verify_carriers(&table, soa_policy).is_err());

    let missing_vec_ty = verify_single_block_func(vec![], vec_ty, |b, _| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::SoaVec(Box::new(SoaVecOp {
                meta: slice_meta,
                action: SoaVecAction::New,
            })),
            vec_ty,
            OriginId(0),
        )
    });
    assert!(missing_vec_ty.verify_carriers(&table, soa_policy).is_err());

    let unexpected_vec_ty =
        verify_single_block_func(vec![ref_pair_ty, USIZE], ref_pair_ty, |b, _| {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::SoaVec(Box::new(SoaVecOp {
                    meta: vec_meta,
                    action: SoaVecAction::SliceGetUnchecked {
                        slice: ValueId(0),
                        index: ValueId(1),
                    },
                })),
                ref_pair_ty,
                OriginId(0),
            )
        });
    assert!(unexpected_vec_ty
        .verify_carriers(&table, soa_policy)
        .is_err());

    let valid_slice_get =
        verify_single_block_func(vec![ref_pair_ty, USIZE], ref_pair_ty, |b, _| {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::SoaVec(Box::new(SoaVecOp {
                    meta: slice_meta,
                    action: SoaVecAction::SliceGetUnchecked {
                        slice: ValueId(0),
                        index: ValueId(1),
                    },
                })),
                ref_pair_ty,
                OriginId(0),
            )
        });
    assert!(valid_slice_get.verify_carriers(&table, soa_policy).is_ok());

    // 3. Throwing Invoke(SoaVec::Push) accepted; infallible Invoke(SoaVec::Clear) rejected.
    let build_invoke = |soa: SoaVecOp| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 88,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![ref_vec_ty, pair_ty],
                result: UNIT,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let _p_vec = b.param(ref_vec_ty, OriginId(0));
        let _p_elem = b.param(pair_ty, OriginId(0));
        let normal = b.block();
        let unwind = b.block();
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Invoke {
                op: Box::new(InvokeOp::call_like(
                    None,
                    OriginId(0),
                    CallLikeThrowingOpKind::SoaVec(Box::new(soa)),
                )),
                normal: BlockTarget::bare(normal),
                unwind: BlockTarget::bare(unwind),
            },
        );
        let u = b.op(normal, OpKind::Const(ConstTree::Unit), UNIT, OriginId(0));
        b.terminate(normal, RTerm::Return(Some(u)));
        b.terminate(unwind, RTerm::Throw(None));
        b.finish()
    };

    let push_invoke = build_invoke(SoaVecOp {
        meta: vec_meta,
        action: SoaVecAction::Push {
            vec: ValueId(0),
            elem: ValueId(1),
        },
    });
    assert!(push_invoke.verify(&table).is_err());
    assert!(push_invoke.verify_carriers(&table, soa_policy).is_ok());

    let clear_invoke = build_invoke(SoaVecOp {
        meta: vec_meta,
        action: SoaVecAction::Clear { vec: ValueId(0) },
    });
    assert!(
        clear_invoke.verify_carriers(&table, soa_policy).is_err(),
        "infallible SoaVec::Clear must be rejected inside RTerm::Invoke"
    );
}

#[test]
fn soa_vec_effects_and_may_unwind_agree_across_all_actions() {
    use super::{SoaVecAction, SoaVecMeta, SoaVecOp};

    let elem_ty = TypeId(500);
    let vec_ty = TypeId(501);
    let all_actions = [
        SoaVecAction::New,
        SoaVecAction::WithCapacity { cap: ValueId(0) },
        SoaVecAction::FromElemZeroed { len: ValueId(0) },
        SoaVecAction::FromArray { array: ValueId(0) },
        SoaVecAction::Capacity { vec: ValueId(0) },
        SoaVecAction::AsPtr { vec: ValueId(0) },
        SoaVecAction::AsMutPtr { vec: ValueId(0) },
        SoaVecAction::AsSlice { vec: ValueId(0) },
        SoaVecAction::AsMutSlice { vec: ValueId(0) },
        SoaVecAction::Reserve {
            vec: ValueId(0),
            used: ValueId(1),
            additional: ValueId(2),
        },
        SoaVecAction::ReserveExact {
            vec: ValueId(0),
            used: ValueId(1),
            additional: ValueId(2),
        },
        SoaVecAction::TryReserve {
            vec: ValueId(0),
            used: ValueId(1),
            additional: ValueId(2),
        },
        SoaVecAction::TryReserveExact {
            vec: ValueId(0),
            used: ValueId(1),
            additional: ValueId(2),
        },
        SoaVecAction::ShrinkTo {
            vec: ValueId(0),
            target: ValueId(1),
        },
        SoaVecAction::TryShrinkTo {
            vec: ValueId(0),
            target: ValueId(1),
        },
        SoaVecAction::GrowOne { vec: ValueId(0) },
        SoaVecAction::Push {
            vec: ValueId(0),
            elem: ValueId(1),
        },
        SoaVecAction::PushMut {
            vec: ValueId(0),
            elem: ValueId(1),
        },
        SoaVecAction::Pop { vec: ValueId(0) },
        SoaVecAction::IntoBoxedSlice { vec: ValueId(0) },
        SoaVecAction::Clear { vec: ValueId(0) },
        SoaVecAction::Truncate {
            vec: ValueId(0),
            len: ValueId(1),
        },
        SoaVecAction::SwapRemove {
            vec: ValueId(0),
            index: ValueId(1),
        },
        SoaVecAction::Resize {
            vec: ValueId(0),
            new_len: ValueId(1),
            val: ValueId(2),
        },
        SoaVecAction::SliceReverse { slice: ValueId(0) },
        SoaVecAction::SliceRevSwap {
            a: ValueId(0),
            b: ValueId(1),
            count: ValueId(2),
        },
        SoaVecAction::SliceGetUnchecked {
            slice: ValueId(0),
            index: ValueId(1),
        },
        SoaVecAction::TypedSwapNonoverlapping {
            a: ValueId(0),
            b: ValueId(1),
        },
        SoaVecAction::PtrCopy {
            src: ValueId(0),
            dst: ValueId(1),
            count: ValueId(2),
            nonoverlapping: false,
            volatile: false,
        },
        SoaVecAction::PtrCopy {
            src: ValueId(0),
            dst: ValueId(1),
            count: ValueId(2),
            nonoverlapping: true,
            volatile: true,
        },
    ];
    for action in all_actions {
        let meta = SoaVecMeta {
            vec_ty: action.requires_vec_ty().then_some(vec_ty),
            elem_ty,
            has_js_ref_cols: false,
        };
        let op = SoaVecOp { meta, action };
        assert_eq!(
            op.may_unwind(),
            op.effects().may_unwind(),
            "may_unwind mismatch for {}",
            op.op_name()
        );
        assert!(
            !op.effects().calls_unknown(),
            "SoA op {} must never call unknown user code",
            op.op_name()
        );
        assert!(
            op.std_op().is_some() ^ op.intrinsic_name().is_some(),
            "SoA op {} must map to exactly one of std_op or intrinsic_name",
            op.op_name()
        );
    }
}
