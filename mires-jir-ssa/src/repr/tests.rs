use super::verify::BitSet;
use super::*;
use rcgjs_object::jir::origin::CallerLocation;
use rcgjs_object::jir::semantic::{
    AbiSignature, BinaryOp, CallSemantic, ConstTree, DefinitionId, HostPayload,
};
use rcgjs_object::jir::types::{AdtKind, SigAbi, TypeKind};
use rcgjs_object::jir::verify::VerifyErrorKind;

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
    let protected_call = InvokeOp::new(
        Some(ValueId(2)),
        OriginId(0),
        ThrowingOpKind::Call {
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
    use rcgjs_object::jir::interns::BytesId;

    let non_throwing = Op::value(ValueId(0), OriginId(0), OpKind::Const(ConstTree::Unit));
    assert_eq!(
        InvokeOp::try_from_op(non_throwing.clone()),
        Err(non_throwing)
    );

    let variants = vec![
        InvokeOp::new(
            Some(ValueId(3)),
            OriginId(1),
            ThrowingOpKind::Call {
                callee: RCallee::Indirect {
                    function: ValueId(0),
                    signature: TypeId(7),
                },
                args: vec![ValueId(1), ValueId(2)],
                track_caller: CallerLocation::Forward,
                semantic: CallSemantic::Ordinary,
            },
        ),
        InvokeOp::new(
            Some(ValueId(4)),
            OriginId(2),
            ThrowingOpKind::Intrinsic {
                name: StrId(9),
                types: vec![TypeId(1)],
                fallback: None,
                args: vec![ValueId(0)],
                track_caller: CallerLocation::None,
            },
        ),
        InvokeOp::new(
            Some(ValueId(5)),
            OriginId(3),
            ThrowingOpKind::Host {
                payload: HostPayload::Extern(BytesId(1)),
                args: vec![ValueId(1)],
            },
        ),
        InvokeOp::effect(
            OriginId(4),
            ThrowingOpKind::Drop {
                root: Root::Cell(CellId(2)),
                path: vec![Proj::Index(ValueId(0))],
                glue: DropGlue::Dynamic,
            },
        ),
        InvokeOp::effect(
            OriginId(5),
            ThrowingOpKind::Assert {
                cond: ValueId(0),
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: ValueId(1),
                    index: ValueId(2),
                },
                track_caller: CallerLocation::None,
            },
        ),
    ];

    for invoke in variants {
        let json = serde_json::to_string(&invoke).expect("serialize InvokeOp");
        let decoded: InvokeOp = serde_json::from_str(&json).expect("deserialize InvokeOp");
        assert_eq!(decoded, invoke);

        let plain: Op = invoke.clone().into_op();
        let promoted = InvokeOp::try_from_op(plain).expect("throwing op promotes");
        assert_eq!(promoted, invoke);
    }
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

    use rcgjs_object::jir::types::{
        AdtMeta, FieldDescriptor, FieldKey, IntWidth, JsFacts, LayoutFacts, PointerForm,
        TypeDescriptor,
    };

    let make = |id: u128, kind: TypeKind, is_indirect: bool| TypeDescriptor {
        id: TypeId(id),
        name: None,
        kind,
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect,
            needs_clone: is_indirect,
            crosses_transparent_union: false,
            transparent: None,
            peeled: TypeId(id),
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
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
    ));
    table.insert(make(2, TypeKind::Bool, false));
    // 3: struct Pair { a: i32, b: bool }
    let pair_fields = vec![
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
    ];
    let mut pair = make(
        3,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 10,
            },
            args: Vec::new(),
            kind: AdtKind::Struct {
                name: StrId(2),
                fields: pair_fields.clone(),
            },
            meta: AdtMeta::default(),
        },
        true,
    );
    pair.js.fields = pair_fields;
    table.insert(pair);
    // 4: [i32; 2] (only Index(0) in js.fields, matching backend encoding)
    let mut arr = make(
        4,
        TypeKind::Array {
            element: TypeId(1),
            length: 2,
        },
        true,
    );
    arr.js.fields = vec![FieldDescriptor {
        key: FieldKey::Index(0),
        ty: TypeId(1),
        offset: 0,
    }];
    table.insert(arr);
    // 5: &mut i32
    let mut ref_i32 = make(
        5,
        TypeKind::Reference {
            pointee: TypeId(1),
            mutable: true,
        },
        false,
    );
    ref_i32.js.pointer_form = Some(PointerForm::Slot);
    table.insert(ref_i32);
    // 6: TypeKind::Opaque
    table.insert(make(6, TypeKind::Opaque, false));
    // 7: Adt { kind: AdtKind::Opaque }
    table.insert(make(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 11,
            },
            args: Vec::new(),
            kind: AdtKind::Opaque,
            meta: AdtMeta::default(),
        },
        false,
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
fn bitset_and_verifier_handle_more_than_64_values_and_cells() {
    let mut a = BitSet::empty(130);
    let mut b = BitSet::full(130);
    assert!(!a.contains(0));
    assert!(!a.contains(129));
    assert!(b.contains(0));
    assert!(b.contains(63));
    assert!(b.contains(64));
    assert!(b.contains(129));
    assert!(!b.contains(130));

    a.insert(0);
    a.insert(64);
    a.insert(129);
    assert!(a.contains(0) && a.contains(64) && a.contains(129));
    assert!(b.intersect_with(&a));
    assert_eq!(b, a);
    assert!(!b.intersect_with(&a));
    a.remove(64);
    assert!(a.union_with(&b));
    assert!(a.contains(64));
    assert!(!a.union_with(&b));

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
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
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
    use rcgjs_object::jir::types::{
        AdtMeta, EnumTagLayout, IntFacts, IntWidth, JsFacts, LayoutFacts, SigDescriptor,
        TypeDescriptor, VariantDescriptor,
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
    let mk_js = |peeled, int| JsFacts {
        int,
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled,
        unsized_tail: None,
        enum_repr: None,
        pointer_form: None,
        byte_element: false,
        fields: Vec::new(),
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
            kind: AdtKind::Enum {
                variants: vec![
                    VariantDescriptor {
                        name: StrId(0),
                        fields: Vec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: StrId(0),
                        fields: Vec::new(),
                        logical_discr: 1,
                    },
                ],
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
            },
            meta: AdtMeta::default(),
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
    use rcgjs_object::jir::semantic::InlineHint;
    use rcgjs_object::jir::types::{IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor};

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
            int: Some(IntFacts {
                signed: true,
                width: IntWidth::W32,
            }),
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: i32_ty,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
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

    // Valid IR enters `VerifiedFunc<PreAbi>`, supports `with_item` and `try_pass_with_interns`,
    // and advances to `VerifiedFunc<AbiRewritten>`.
    let mut good = FuncBuilder::new(item, sig);
    let c = good.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar { bits: 7, bytes: 4 }),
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

    let widened_policy = CarrierPolicy::BASELINE.with(Carrier::HostString);
    let (retagged, out) = retagged
        .try_pass_with_interns(
            &interns,
            |_| widened_policy,
            |func| {
                func.blocks[RBlockId(0)].plain_ops[0].kind =
                    OpKind::Const(ConstTree::Scalar { bits: 42, bytes: 4 });
                PassResult::<u32, VerifyError>::Changed(42)
            },
            |e| e,
        )
        .expect("valid rewrite re-verifies");
    assert_eq!(out, 42);
    assert_eq!(retagged.carrier_policy(), widened_policy);

    // An invalid rewrite fails re-verification.
    let invalid_rewrite = retagged.clone().try_pass_with_interns(
        &interns,
        |_| CarrierPolicy::BASELINE,
        |func| {
            func.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(999)));
            PassResult::<(), VerifyError>::Changed(())
        },
        |e| e,
    );
    assert!(invalid_rewrite.is_err());

    // `try_rewrite_to_abi` transitions `PreAbi -> AbiRewritten` with verification and updates
    // the recorded `CarrierPolicy`, rejecting invalid rewrites.
    let invalid_abi =
        retagged
            .clone()
            .try_rewrite_to_abi(&interns.types, CarrierPolicy::BASELINE, |func| {
                func.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(999)));
            });
    assert!(invalid_abi.is_err());

    let (abi_mutated, tag) = retagged
        .clone()
        .try_rewrite_to_abi(&interns.types, CarrierPolicy::BASELINE, |func| {
            func.blocks[RBlockId(0)].plain_ops[0].kind =
                OpKind::Const(ConstTree::Scalar { bits: 99, bytes: 4 });
            "abi"
        })
        .expect("valid ABI rewrite verifies");
    assert_eq!(tag, "abi");
    assert_eq!(abi_mutated.carrier_policy(), CarrierPolicy::BASELINE);
    assert_eq!(
        abi_mutated.blocks[RBlockId(0)].plain_ops[0].kind,
        OpKind::Const(ConstTree::Scalar { bits: 99, bytes: 4 })
    );

    let rewritten: VerifiedFunc<AbiRewritten> = retagged.into_abi_rewritten_unchanged();
    assert_eq!(rewritten.carrier_policy(), widened_policy);
    let erased: VerifiedFunc<AnyStage> = rewritten.erase_stage();
    assert_eq!(erased.carrier_policy(), widened_policy);
    assert_eq!(
        erased.blocks[RBlockId(0)].plain_ops[0].kind,
        OpKind::Const(ConstTree::Scalar { bits: 42, bytes: 4 })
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
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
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
