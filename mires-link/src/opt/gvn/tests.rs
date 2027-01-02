use super::*;
use crate::analysis::{callgraph, effects};
use crate::item::JsName;
use crate::jir::interns::StrId;
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{BlockTarget, FuncBuilder, RAssertMessage, SwitchCase};
use crate::jir::repr::{Proj, RCallee, Root};
use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
use crate::jir::semantic::{ConstTree, TypeId};
use crate::jir::types::{AdtKind, TypeKind};
use crate::jir::types::{
    FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
    PinnedBoundary, PointerForm, StructBoundaryKind, StructMeta, TypeDescriptor,
};
use crate::opt::{dce, range, witness};
use mires_object::index_vec::IndexVec;

const O: OriginId = OriginId(0);
const U32: TypeId = TypeId(1);
const BOOL: TypeId = TypeId(2);
const SLICE_U32: TypeId = TypeId(3);
const REF_SLICE_U32: TypeId = TypeId(4);
const REF_REF_SLICE_U32: TypeId = TypeId(5);
const HOLDER: TypeId = TypeId(6);
const REF_HOLDER: TypeId = TypeId(7);
const REF_U32: TypeId = TypeId(8);
const MUT_REF_U32: TypeId = TypeId(9);

fn base_js(id: TypeId) -> JsFacts {
    JsFacts::plain(id)
}

fn make_table() -> TypeTable {
    let mut table = TypeTable::new();
    let mut u32_js = base_js(U32);
    u32_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    table.insert(TypeDescriptor {
        id: U32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: u32_js,
    });
    table.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: base_js(BOOL),
    });
    table.insert(TypeDescriptor {
        id: SLICE_U32,
        name: None,
        kind: TypeKind::Slice(U32),
        layout: LayoutFacts::default(),
        js: base_js(SLICE_U32),
    });
    for (id, pointee, form, mutable) in [
        (REF_SLICE_U32, SLICE_U32, PointerForm::FatSlice, false),
        (REF_REF_SLICE_U32, REF_SLICE_U32, PointerForm::Slot, false),
        (REF_HOLDER, HOLDER, PointerForm::Thin, false),
        (REF_U32, U32, PointerForm::Slot, false),
        (MUT_REF_U32, U32, PointerForm::Slot, true),
    ] {
        let mut js = base_js(id);
        js.shape = JsShape::Pointer(form);
        table.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(
                if form == PointerForm::FatSlice { 8 } else { 4 },
                std::num::NonZeroU64::new(4).unwrap(),
            ),
            js,
        });
    }
    let holder_fields = IndexVec::from(vec![FieldDescriptor {
        key: FieldKey::Name(StrId(0)),
        ty: REF_SLICE_U32,
        offset: 0,
    }]);
    let mut holder_js = base_js(HOLDER);
    holder_js.is_indirect = true;
    holder_js.needs_clone = true;
    table.insert(TypeDescriptor {
        id: HOLDER,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 42,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(1),
                fields: holder_fields,
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: holder_js,
    });
    table
}

fn builder(args: Vec<TypeId>, result: TypeId) -> FuncBuilder {
    FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 0,
        },
        Signature {
            arguments: args.clone(),
            result,
            abi: AbiSignature {
                parameters: args.len() as u16,
                ..AbiSignature::default()
            },
        },
    )
}

fn build_reloaded_slice_bounds_func() -> Func {
    let mut b = builder(vec![REF_HOLDER, U32, BOOL], U32);
    let entry = FuncBuilder::ENTRY;
    let then_bb = b.block();
    let else_bb = b.block();

    let holder = b.param(REF_HOLDER, O);
    let idx = b.param(U32, O);
    let cond = b.param(BOOL, O);

    let load_and_assert = |b: &mut FuncBuilder, bb: RBlockId| {
        let bv = b.op(
            bb,
            OpKind::BorrowView {
                root: Root::Value(holder),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: REF_SLICE_U32,
                    },
                ],
                mutable: false,
            },
            REF_REF_SLICE_U32,
            O,
        );
        let slice = b.op(bb, OpKind::Deref(bv), REF_SLICE_U32, O);
        let len = b.op(
            bb,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE_U32,
            },
            U32,
            O,
        );
        let cmp = b.op(
            bb,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: idx,
                r: len,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.effect(
            bb,
            OpKind::Assert {
                cond: cmp,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: len,
                    index: idx,
                },
                track_caller: CallerLocation::NotTracked,
            },
            O,
        );
        slice
    };

    let _ak = load_and_assert(&mut b, entry);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, else_bb)],
            default: BlockTarget::bare(then_bb),
        },
    );

    let al = load_and_assert(&mut b, then_bb);
    let elem_ptr = b.op(
        then_bb,
        OpKind::BorrowView {
            root: Root::Value(al),
            path: vec![Proj::Deref, Proj::Index(idx)],
            mutable: false,
        },
        REF_U32,
        O,
    );
    let elem = b.op(then_bb, OpKind::Deref(elem_ptr), U32, O);
    b.terminate(then_bb, RTerm::Return(Some(elem)));

    let zero = b.op(
        else_bb,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    b.terminate(else_bb, RTerm::Return(Some(zero)));
    b.finish()
}

#[test]
fn pure_expr_gvn_across_dom_tree_with_commutativity() {
    let table = make_table();
    let mut b = builder(vec![U32, U32, BOOL], U32);
    let entry = FuncBuilder::ENTRY;
    let then_bb = b.block();
    let else_bb = b.block();

    let x = b.param(U32, O);
    let y = b.param(U32, O);
    let cond = b.param(BOOL, O);

    let sum1 = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x,
            r: y,
            ty: U32,
        },
        U32,
        O,
    );
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, else_bb)],
            default: BlockTarget::bare(then_bb),
        },
    );

    let sum2 = b.op(
        then_bb,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: y,
            r: x,
            ty: U32,
        },
        U32,
        O,
    );
    let res = b.op(
        then_bb,
        OpKind::Binary {
            op: BinaryOp::Mul,
            l: sum2,
            r: sum1,
            ty: U32,
        },
        U32,
        O,
    );
    b.terminate(then_bb, RTerm::Return(Some(res)));

    let diff = b.op(
        else_bb,
        OpKind::Binary {
            op: BinaryOp::Sub,
            l: x,
            r: y,
            ty: U32,
        },
        U32,
        O,
    );
    b.terminate(else_bb, RTerm::Return(Some(diff)));

    let mut func = b.finish();
    assert!(run(&mut func, &table, None));
    func.verify(&table).expect("post-GVN func verifies");
    assert!(
        matches!(
            func.blocks[then_bb].plain_ops[1].kind,
            OpKind::Binary {
                op: BinaryOp::Mul,
                l,
                r,
                ..
            } if l == sum1 && r == sum1
        ),
        "expected commuted y + x to be replaced by sum1"
    );
}

#[test]
fn duplicate_load_across_assert_and_branch_eliminates_duplicate_assert_in_gvn() {
    let table = make_table();
    let mut func = build_reloaded_slice_bounds_func();
    func.verify(&table).expect("initial func verifies");

    let mut witnesses = witness::WitnessBatch::new();
    assert!(run_with_interns_and_effects(
        &mut func,
        &table,
        None,
        None,
        &mut witnesses.closed
    ));
    func.verify(&table).expect("post-GVN func verifies");
    assert_eq!(
        func.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::Assert { .. }))
            .count(),
        1,
        "dominating entry bounds check must be preserved"
    );
    assert_eq!(
        func.blocks[RBlockId(1)]
            .plain_ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::Assert { .. }))
            .count(),
        0,
        "dominated duplicate bounds check must be eliminated directly by GVN"
    );
    assert!(dce::run_with(
        &mut func,
        &table,
        &dce::Options::default(),
        &mut witnesses.closed
    ));
    func.verify(&table).expect("post-DCE func verifies");

    let _range_stats = range::run(&mut func, &table, &mut witnesses);
    func.verify(&table).expect("post-range func verifies");
    witnesses.check(&func, &table).expect("all witnesses check");
}

#[test]
fn pipeline_optimize_unifies_reloaded_slice_and_elides_bounds_check_with_witness() {
    let mut interns = Interns::new();
    for desc in make_table().iter() {
        interns.intern_type(desc.clone());
    }
    let table = &interns.types;
    let mut func = build_reloaded_slice_bounds_func();
    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let mut stats = crate::opt::OptStats::default();
    crate::opt::optimize(&mut func, table, &interns, &opts, &mut stats)
        .expect("full pipeline with witness check succeeds");
    assert_eq!(stats.witnesses_failed, 0);
    let remaining_asserts: usize = func
        .blocks
        .iter()
        .flat_map(|b| b.plain_ops.iter())
        .filter(|op| matches!(op.kind, OpKind::Assert { .. }))
        .count();
    assert_eq!(
        remaining_asserts, 1,
        "only the single dominating entry bounds check should remain after full optimization"
    );
    func.verify(table).expect("final optimized func verifies");
}

#[test]
fn store_mutating_call_loop_header_and_sibling_do_not_reuse_loads() {
    let table = make_table();

    // 1. `StoreThrough` invalidates cached loads.
    {
        let mut b = builder(vec![MUT_REF_U32, U32], U32);
        let e = FuncBuilder::ENTRY;
        let p = b.param(MUT_REF_U32, O);
        let v = b.param(U32, O);
        let a = b.op(e, OpKind::Deref(p), U32, O);
        b.effect(e, OpKind::StoreThrough { ptr: p, v }, O);
        let c = b.op(e, OpKind::Deref(p), U32, O);
        let sum = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: a,
                r: c,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(sum)));
        let mut func = b.finish();
        assert!(!run(&mut func, &table, None));
        func.verify(&table).expect("verifies");
    }

    // 2. Opaque / mutating `Call` invalidates cached loads.
    {
        let mut b = builder(vec![REF_U32], U32);
        let e = FuncBuilder::ENTRY;
        let p = b.param(REF_U32, O);
        let a = b.op(e, OpKind::Deref(p), U32, O);
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 9,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(10),
                },
                args: vec![p],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        let c = b.op(e, OpKind::Deref(p), U32, O);
        let sum = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: a,
                r: c,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(sum)));
        let mut func = b.finish();
        assert!(!run(&mut func, &table, None));
        func.verify(&table).expect("verifies");
    }

    // 3. Multi-predecessor loop header invalidates cached loads from preheader.
    {
        let mut b = builder(vec![MUT_REF_U32, BOOL], U32);
        let e = FuncBuilder::ENTRY;
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let p = b.param(MUT_REF_U32, O);
        let cond = b.param(BOOL, O);

        let pre_load = b.op(e, OpKind::Deref(p), U32, O);
        b.terminate(e, RTerm::Goto(BlockTarget::bare(header)));

        let hdr_load = b.op(header, OpKind::Deref(p), U32, O);
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );

        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: hdr_load,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.effect(body, OpKind::StoreThrough { ptr: p, v: next }, O);
        b.terminate(body, RTerm::Goto(BlockTarget::bare(header)));

        let out = b.op(
            exit,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: pre_load,
                r: hdr_load,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(exit, RTerm::Return(Some(out)));

        let mut func = b.finish();
        assert!(!run(&mut func, &table, None));
        func.verify(&table).expect("verifies");
    }

    // 4. Non-dominating sibling branch facts and loads never leak across siblings.
    {
        let mut b = builder(vec![REF_U32, BOOL], U32);
        let e = FuncBuilder::ENTRY;
        let left = b.block();
        let right = b.block();
        let p = b.param(REF_U32, O);
        let cond = b.param(BOOL, O);

        b.terminate(
            e,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, right)],
                default: BlockTarget::bare(left),
            },
        );
        let l_val = b.op(left, OpKind::Deref(p), U32, O);
        b.terminate(left, RTerm::Return(Some(l_val)));

        let r_val = b.op(right, OpKind::Deref(p), U32, O);
        b.terminate(right, RTerm::Return(Some(r_val)));

        let mut func = b.finish();
        assert!(!run(&mut func, &table, None));
        func.verify(&table).expect("verifies");
    }
}

#[test]
fn dominated_switch_and_negated_cmp_fold_with_valid_witnesses() {
    let table = make_table();

    for (inner_op, expect_default) in [(BinaryOp::Gt, true), (BinaryOp::Le, false)] {
        let mut b = builder(vec![U32], U32);
        let entry = FuncBuilder::ENTRY;
        let outer_then = b.block();
        let inner_then = b.block();
        let inner_else = b.block();
        let outer_else = b.block();

        let e = b.param(U32, O);
        let z1 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let gt1 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Gt,
                l: e,
                r: z1,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: gt1,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, outer_else)],
                default: BlockTarget::bare(outer_then),
            },
        );

        let z2 = b.op(
            outer_then,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let inner_cmp = b.op(
            outer_then,
            OpKind::Binary {
                op: inner_op,
                l: e,
                r: z2,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            outer_then,
            RTerm::Switch {
                scrut: inner_cmp,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, inner_else)],
                default: BlockTarget::bare(inner_then),
            },
        );

        for (blk, val) in [(inner_then, 1), (inner_else, 2), (outer_else, 3)] {
            let k = b.op(
                blk,
                OpKind::Const(ConstTree::Scalar {
                    bits: val,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            b.terminate(blk, RTerm::Return(Some(k)));
        }

        let mut func = b.finish();
        let mut witnesses = Vec::new();
        assert!(run_with_interns_and_effects(
            &mut func,
            &table,
            None,
            None,
            &mut witnesses
        ));
        let expected_target = if expect_default {
            inner_then
        } else {
            inner_else
        };
        assert_eq!(
            func.blocks[outer_then].term,
            RTerm::Goto(BlockTarget::bare(expected_target))
        );
        assert_eq!(witnesses.len(), 1);
        func.verify(&table).expect("folded func verifies");
        witness::check_closed(&witnesses, &table).expect("BranchFold witness checks");
    }
}

#[test]
fn moved_value_is_never_reused_after_move() {
    let table = make_table();
    // 1. A Copy scalar moved via `OpKind::Move` is safely normalized to `OpKind::Copy` when GVN
    //    shares it, preserving SSA verification with zero `UseAfterMove`.
    {
        let mut b = builder(vec![U32, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let x = b.param(U32, O);
        let y = b.param(U32, O);
        let s1 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: x,
                r: y,
                ty: U32,
            },
            U32,
            O,
        );
        let moved_s1 = b.op(entry, OpKind::Move(s1), U32, O);
        let s2 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: x,
                r: y,
                ty: U32,
            },
            U32,
            O,
        );
        let out = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: moved_s1,
                r: s2,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(out)));

        let mut func = b.finish();
        func.verify(&table).expect("initial verifies");
        assert!(run(&mut func, &table, None));
        func.verify(&table)
            .expect("post-GVN promotes Copy scalar Move->Copy without UseAfterMove");
    }

    // 2. A non-Copy `&mut` reference moved via `OpKind::Move` is NEVER normalized to `Copy` and
    //    NEVER reused after the move.
    {
        let mut b = builder(vec![U32], U32);
        let entry = FuncBuilder::ENTRY;
        let x = b.param(U32, O);
        let cell = b.cell(U32, false, O);
        b.effect(entry, OpKind::CellAlloc(cell), O);
        b.effect(entry, OpKind::CellStore { cell, v: x }, O);
        let r1 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        let moved_r1 = b.op(entry, OpKind::Move(r1), MUT_REF_U32, O);
        let r2 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        let v1 = b.op(entry, OpKind::Deref(moved_r1), U32, O);
        let v2 = b.op(entry, OpKind::Deref(r2), U32, O);
        let out = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: v1,
                r: v2,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(out)));

        let mut func = b.finish();
        func.verify(&table).expect("initial &mut move verifies");
        let _ = run(&mut func, &table, None);
        assert!(
            func.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| op.kind == OpKind::Move(r1)),
            "&mut Move must never be rewritten to Copy"
        );
        func.verify(&table)
            .expect("post-GVN &mut move verifies without UseAfterMove");
    }
}

#[test]
fn readonly_effects_callee_preserves_loads_while_mutating_callee_invalidates() {
    let mut interns = Interns::new();
    for desc in make_table().iter() {
        interns.intern_type(desc.clone());
    }
    let ro_name = interns.intern_str("readonly_helper");
    let rw_name = interns.intern_str("mutating_helper");

    let mk_item = |hash| ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: hash,
        },
        instantiation: 0,
    };
    let (ro_item, rw_item) = (mk_item(20), mk_item(21));

    let ro_fn = {
        let mut b = FuncBuilder::new(
            ro_item,
            Signature {
                arguments: vec![REF_U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p = b.param(REF_U32, O);
        let v = b.op(FuncBuilder::ENTRY, OpKind::Deref(p), U32, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v)));
        b.finish()
    };

    let rw_fn = {
        let mut b = FuncBuilder::new(
            rw_item,
            Signature {
                arguments: vec![MUT_REF_U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p = b.param(MUT_REF_U32, O);
        let seven = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: p, v: seven },
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(seven)));
        b.finish()
    };

    let build_caller = |callee_item: ItemId, link_name: StrId, ptr_ty: TypeId| {
        let mut b = builder(vec![ptr_ty], U32);
        let e = FuncBuilder::ENTRY;
        let p = b.param(ptr_ty, O);
        let a = b.op(e, OpKind::Deref(p), U32, O);
        let _call_res = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee_item,
                    link_name,
                },
                args: vec![p],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            O,
        );
        let c = b.op(e, OpKind::Deref(p), U32, O);
        let sum = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: a,
                r: c,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(sum)));
        (b.finish(), a)
    };

    let (mut caller_ro, a_ro) = build_caller(ro_item, ro_name, REF_U32);
    let (mut caller_rw, _a_rw) = build_caller(rw_item, rw_name, MUT_REF_U32);

    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::new("readonly_helper".to_owned()), Ok(ro_fn));
    funcs.insert(JsName::new("mutating_helper".to_owned()), Ok(rw_fn));
    funcs.insert(JsName::new("caller_ro".to_owned()), Ok(caller_ro.clone()));
    funcs.insert(JsName::new("caller_rw".to_owned()), Ok(caller_rw.clone()));
    let interns_map: BTreeMap<JsName, &Interns> =
        funcs.keys().map(|k| (k.clone(), &interns)).collect();
    let graph = callgraph::build(&funcs, &interns_map);
    let summaries = effects::compute(&funcs, &interns_map, &graph);

    let mut w = Vec::new();
    assert!(run_with_interns_and_effects(
        &mut caller_ro,
        &interns.types,
        Some(&interns),
        Some(&summaries),
        &mut w
    ));
    assert!(matches!(
        caller_ro.blocks[FuncBuilder::ENTRY].plain_ops[3].kind,
        OpKind::Binary {
            op: BinaryOp::Add,
            l,
            r,
            ..
        } if l == a_ro && r == a_ro
    ));
    caller_ro
        .verify(&interns.types)
        .expect("caller_ro verifies");

    assert!(!run_with_interns_and_effects(
        &mut caller_rw,
        &interns.types,
        Some(&interns),
        Some(&summaries),
        &mut w
    ));
    caller_rw
        .verify(&interns.types)
        .expect("caller_rw verifies");
}

#[test]
fn div_rem_and_float_negated_cmp_are_never_unsoundly_merged() {
    const F64: TypeId = TypeId(20);
    let mut table = make_table();
    table.insert(TypeDescriptor {
        id: F64,
        name: None,
        kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: base_js(F64),
    });

    // Div and Rem must not be GVN'd.
    {
        let mut b = builder(vec![U32, U32], U32);
        let e = FuncBuilder::ENTRY;
        let x = b.param(U32, O);
        let y = b.param(U32, O);
        let d1 = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Div,
                l: x,
                r: y,
                ty: U32,
            },
            U32,
            O,
        );
        let d2 = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Div,
                l: x,
                r: y,
                ty: U32,
            },
            U32,
            O,
        );
        let sum = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: d1,
                r: d2,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(sum)));
        let mut func = b.finish();
        assert!(!run(&mut func, &table, None));
        func.verify(&table).expect("verifies");
    }

    // Float `!(a < b)` must NOT imply `a >= b` (NaN violates trichotomy).
    {
        let mut b = builder(vec![F64, F64], U32);
        let entry = FuncBuilder::ENTRY;
        let not_lt_bb = b.block();
        let lt_bb = b.block();
        let ge_bb = b.block();
        let nan_bb = b.block();
        let a = b.param(F64, O);
        let c = b.param(F64, O);
        let lt = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: a,
                r: c,
                ty: F64,
            },
            BOOL,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: lt,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, not_lt_bb)],
                default: BlockTarget::bare(lt_bb),
            },
        );
        let ge = b.op(
            not_lt_bb,
            OpKind::Binary {
                op: BinaryOp::Ge,
                l: a,
                r: c,
                ty: F64,
            },
            BOOL,
            O,
        );
        b.terminate(
            not_lt_bb,
            RTerm::Switch {
                scrut: ge,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, nan_bb)],
                default: BlockTarget::bare(ge_bb),
            },
        );
        for (blk, val) in [(lt_bb, 1), (ge_bb, 2), (nan_bb, 3)] {
            let k = b.op(
                blk,
                OpKind::Const(ConstTree::Scalar {
                    bits: val,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            b.terminate(blk, RTerm::Return(Some(k)));
        }
        let mut func = b.finish();
        let mut w = Vec::new();
        assert!(!run_with_interns_and_effects(
            &mut func, &table, None, None, &mut w
        ));
        assert!(matches!(func.blocks[not_lt_bb].term, RTerm::Switch { .. }));
        func.verify(&table).expect("verifies");
    }
}

fn make_disjoint_table() -> (
    Interns,
    TypeId,
    TypeId,
    TypeId,
    TypeId,
    TypeId,
    TypeId,
    TypeId,
    TypeId,
    TypeId,
) {
    const ARR4_U32: TypeId = TypeId(30);
    const MUT_REF_ARR4: TypeId = TypeId(31);
    const RAW_MUT_ARR4: TypeId = TypeId(32);
    const PAIR_TY: TypeId = TypeId(33);
    const MUT_REF_PAIR: TypeId = TypeId(34);
    const UNION_TY: TypeId = TypeId(35);
    const MUT_REF_UNION: TypeId = TypeId(36);
    const TWO_PTRS_TY: TypeId = TypeId(37);
    const MUT_REF_TWO_PTRS: TypeId = TypeId(38);

    let mut interns = Interns::new();
    for desc in make_table().iter() {
        interns.intern_type(desc.clone());
    }
    let mut arr_js = base_js(ARR4_U32);
    arr_js.is_indirect = true;
    arr_js.needs_clone = true;
    interns.intern_type(TypeDescriptor {
        id: ARR4_U32,
        name: None,
        kind: TypeKind::Array {
            element: U32,
            length: 4,
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
        js: arr_js,
    });
    let mut ref_arr_js = base_js(MUT_REF_ARR4);
    ref_arr_js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.intern_type(TypeDescriptor {
        id: MUT_REF_ARR4,
        name: None,
        kind: TypeKind::Reference {
            pointee: ARR4_U32,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: ref_arr_js,
    });
    let mut raw_arr_js = base_js(RAW_MUT_ARR4);
    raw_arr_js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.intern_type(TypeDescriptor {
        id: RAW_MUT_ARR4,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: ARR4_U32,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: raw_arr_js,
    });

    let pair_fields = IndexVec::from(vec![
        FieldDescriptor {
            key: FieldKey::Name(interns.intern_str("a")),
            ty: U32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(interns.intern_str("b")),
            ty: U32,
            offset: 4,
        },
    ]);
    let mut pair_js = base_js(PAIR_TY);
    pair_js.is_indirect = true;
    pair_js.needs_clone = true;
    let pair_name = interns.intern_str("Pair");
    interns.intern_type(TypeDescriptor {
        id: PAIR_TY,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 33,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: pair_name,
                fields: pair_fields,
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: pair_js,
    });
    let mut ref_pair_js = base_js(MUT_REF_PAIR);
    ref_pair_js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.intern_type(TypeDescriptor {
        id: MUT_REF_PAIR,
        name: None,
        kind: TypeKind::Reference {
            pointee: PAIR_TY,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: ref_pair_js,
    });

    let union_fields = IndexVec::from(vec![
        FieldDescriptor {
            key: FieldKey::Name(interns.intern_str("ua")),
            ty: U32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(interns.intern_str("ub")),
            ty: U32,
            offset: 0,
        },
    ]);
    let mut union_js = base_js(UNION_TY);
    union_js.is_indirect = true;
    union_js.needs_clone = true;
    let union_name = interns.intern_str("U");
    interns.intern_type(TypeDescriptor {
        id: UNION_TY,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 35,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: union_name,
                fields: union_fields,
                opaque: false,
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: union_js,
    });
    let mut ref_union_js = base_js(MUT_REF_UNION);
    ref_union_js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.intern_type(TypeDescriptor {
        id: MUT_REF_UNION,
        name: None,
        kind: TypeKind::Reference {
            pointee: UNION_TY,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: ref_union_js,
    });

    let two_ptrs_fields = IndexVec::from(vec![
        FieldDescriptor {
            key: FieldKey::Name(interns.intern_str("p")),
            ty: MUT_REF_U32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(interns.intern_str("q")),
            ty: MUT_REF_U32,
            offset: 4,
        },
    ]);
    let mut two_ptrs_js = base_js(TWO_PTRS_TY);
    two_ptrs_js.is_indirect = true;
    two_ptrs_js.needs_clone = true;
    let two_ptrs_name = interns.intern_str("TwoPtrs");
    interns.intern_type(TypeDescriptor {
        id: TWO_PTRS_TY,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 37,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: two_ptrs_name,
                fields: two_ptrs_fields,
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: two_ptrs_js,
    });
    let mut ref_two_ptrs_js = base_js(MUT_REF_TWO_PTRS);
    ref_two_ptrs_js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.intern_type(TypeDescriptor {
        id: MUT_REF_TWO_PTRS,
        name: None,
        kind: TypeKind::Reference {
            pointee: TWO_PTRS_TY,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: ref_two_ptrs_js,
    });

    (
        interns,
        ARR4_U32,
        MUT_REF_ARR4,
        RAW_MUT_ARR4,
        PAIR_TY,
        MUT_REF_PAIR,
        UNION_TY,
        MUT_REF_UNION,
        TWO_PTRS_TY,
        MUT_REF_TWO_PTRS,
    )
}

#[test]
fn disjoint_constant_index_stores_preserve_other_elements_and_match_entry_deref() {
    let (interns, arr4, mut_ref_arr4, ..) = make_disjoint_table();
    let table = &interns.types;

    let mut b = builder(vec![mut_ref_arr4], U32);
    let e = FuncBuilder::ENTRY;
    let state = b.param(mut_ref_arr4, O);

    // Entry whole-array `Deref(state)` followed by `ConstantIndex(0..4)` reads.
    let snap = b.op(e, OpKind::Deref(state), arr4, O);
    let mut entry_vals = Vec::new();
    for k in 0..4u64 {
        let p = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(snap),
                path: vec![Proj::ConstantIndex {
                    offset: k,
                    min_length: 4,
                    from_end: false,
                }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        entry_vals.push(b.op(e, OpKind::Deref(p), U32, O));
    }

    // Exit updates `state[0..4]` sequentially; each store invalidates ONLY its own slot
    // while preserving remaining disjoint slots (including `Index(Const)` and `from_end`).
    let mut reload_vals = Vec::new();
    let mut stored_vals = Vec::new();
    for (k, delta) in [(0u64, 10u128), (1, 20), (2, 30), (3, 40)] {
        let read_proj = match k {
            0 | 2 => {
                let idx_c = b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar {
                        bits: u128::from(k),
                        width: IntWidth::W32,
                    }),
                    U32,
                    O,
                );
                Proj::Index(idx_c)
            }
            1 => Proj::ConstantIndex {
                offset: 1,
                min_length: 4,
                from_end: false,
            },
            _ => Proj::ConstantIndex {
                offset: 1,
                min_length: 4,
                from_end: true,
            },
        };
        let rp = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(state),
                path: vec![Proj::Deref, read_proj],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let loaded = b.op(e, OpKind::Deref(rp), U32, O);
        reload_vals.push(loaded);
        let dc = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: delta,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let sum = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: loaded,
                r: dc,
                ty: U32,
            },
            U32,
            O,
        );
        let wp = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(state),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: k,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        b.effect(e, OpKind::StoreThrough { ptr: wp, v: sum }, O);
        stored_vals.push(sum);
    }

    // Reload `state[0]` AFTER storing to it (must NOT reuse stale `entry_vals[0]`) and read
    // `snap[0]` (must still observe the pre-store snapshot value, not the updated `state[0]`).
    let rp0_after = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(state),
            path: vec![
                Proj::Deref,
                Proj::ConstantIndex {
                    offset: 0,
                    min_length: 4,
                    from_end: false,
                },
            ],
            mutable: false,
        },
        REF_U32,
        O,
    );
    let state0_after = b.op(e, OpKind::Deref(rp0_after), U32, O);
    let sp0_after = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(snap),
            path: vec![Proj::ConstantIndex {
                offset: 0,
                min_length: 4,
                from_end: false,
            }],
            mutable: false,
        },
        REF_U32,
        O,
    );
    let snap0_after = b.op(e, OpKind::Deref(sp0_after), U32, O);
    let ret = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: state0_after,
            r: snap0_after,
            ty: U32,
        },
        U32,
        O,
    );
    b.terminate(e, RTerm::Return(Some(ret)));

    let before = b.finish();
    before.verify(table).expect("pre verify");
    let mut after = before.clone();
    assert!(run(&mut after, table, None));
    after.verify(table).expect("post verify");

    // All 4 exit `Add` ops must reuse `entry_vals[0..4]` directly (eliminating the 4 reloads).
    let add_lhs: Vec<ValueId> = after.blocks[e]
        .plain_ops
        .iter()
        .filter_map(|op| match op.kind {
            OpKind::Binary {
                op: BinaryOp::Add,
                l,
                ..
            } => Some(l),
            _ => None,
        })
        .collect();
    assert_eq!(&add_lhs[..4], &entry_vals[..]);
    // The final `Add(state0_after, snap0_after)` must forward `state0_after` to the stored
    // `stored_vals[0]` (never stale `entry_vals[0]`).
    assert_eq!(add_lhs[4], stored_vals[0]);
    assert_ne!(add_lhs[4], entry_vals[0]);

    // Differential check via `mires-interp` (verifies return value AND mutated heap state).
    let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
        Err(mires_interp::Trap::Hook("unexpected".to_owned()))
    };
    let hooks = mires_interp::Hooks::new(&hook);
    let cases: Vec<mires_interp::InputCase> = vec![
        Box::new(move |heap| {
            let id = heap.alloc(mires_interp::Value::Aggregate {
                ty: arr4,
                variant: 0,
                fields: [1u128, 2, 3, 4]
                    .into_iter()
                    .map(|n| mires_interp::Value::from_int(n, mires_interp::IntWidth::W32, false))
                    .collect(),
            });
            vec![mires_interp::Value::Ptr(mires_interp::Location::root(id))]
        }),
        Box::new(move |heap| {
            let id = heap.alloc(mires_interp::Value::Aggregate {
                ty: arr4,
                variant: 0,
                fields: [100u128, 200, 300, 400]
                    .into_iter()
                    .map(|n| mires_interp::Value::from_int(n, mires_interp::IntWidth::W32, false))
                    .collect(),
            });
            vec![mires_interp::Value::Ptr(mires_interp::Location::root(id))]
        }),
    ];
    mires_interp::compare_funcs(&before, &after, table, &interns, &hooks, &cases)
        .expect("disjoint ConstantIndex invalidation must preserve observable semantics");
}

#[test]
fn disjoint_struct_fields_preserved_while_union_and_whole_struct_invalidate() {
    let (interns, _, _, _, pair_ty, mut_ref_pair, _, mut_ref_union, ..) = make_disjoint_table();
    let table = &interns.types;

    // 1. Struct: writing `(*p).a` preserves `(*p).b`, while writing whole `*p` invalidates `(*p).b`.
    {
        let mut b = builder(vec![mut_ref_pair, U32], U32);
        let e = FuncBuilder::ENTRY;
        let p = b.param(mut_ref_pair, O);
        let v = b.param(U32, O);

        let pb1 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let b1 = b.op(e, OpKind::Deref(pb1), U32, O);

        let pa = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        b.effect(e, OpKind::StoreThrough { ptr: pa, v }, O);

        // Disjoint reload of `(*p).b` -> MUST CSE to `b1`!
        let pb2 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let b2 = b.op(e, OpKind::Deref(pb2), U32, O);

        // Overwrite whole `*p` -> MUST invalidate `(*p).b`!
        let new_pair = b.op(
            e,
            OpKind::Aggregate {
                ty: pair_ty,
                variant: 0,
                active_field: None,
                fields: vec![v, v],
            },
            pair_ty,
            O,
        );
        b.effect(
            e,
            OpKind::StoreThrough {
                ptr: p,
                v: new_pair,
            },
            O,
        );
        let pb3 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let b3 = b.op(e, OpKind::Deref(pb3), U32, O);
        let sum = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: b2,
                r: b3,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(sum)));

        let before = b.finish();
        let mut after = before.clone();
        assert!(run(&mut after, table, None));
        after.verify(table).expect("post verify");
        let final_add = after.blocks[e]
            .plain_ops
            .iter()
            .rev()
            .find(|op| {
                matches!(
                    op.kind,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        ..
                    }
                )
            })
            .expect("final add");
        assert!(
            matches!(final_add.kind, OpKind::Binary { l, r, .. } if l == b1 && r == b3),
            "b2 must CSE to b1 while post-whole-store b3 must stay fresh"
        );

        let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
            Err(mires_interp::Trap::Hook("unexpected".to_owned()))
        };
        let hooks = mires_interp::Hooks::new(&hook);
        let cases: Vec<mires_interp::InputCase> = vec![Box::new(move |heap| {
            let id = heap.alloc(mires_interp::Value::Aggregate {
                ty: pair_ty,
                variant: 0,
                fields: vec![
                    mires_interp::Value::from_int(5, mires_interp::IntWidth::W32, false),
                    mires_interp::Value::from_int(9, mires_interp::IntWidth::W32, false),
                ],
            });
            vec![
                mires_interp::Value::Ptr(mires_interp::Location::root(id)),
                mires_interp::Value::from_int(42, mires_interp::IntWidth::W32, false),
            ]
        })];
        mires_interp::compare_funcs(&before, &after, table, &interns, &hooks, &cases)
            .expect("struct field vs whole-struct invalidation preserves semantics");
    }

    // 2. Union: writing `(*u).0` MUST invalidate `(*u).1` (fields overlap in memory!).
    {
        let mut b = builder(vec![mut_ref_union, U32], U32);
        let e = FuncBuilder::ENTRY;
        let u = b.param(mut_ref_union, O);
        let v = b.param(U32, O);

        let ub1_ptr = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(u),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let ub1 = b.op(e, OpKind::Deref(ub1_ptr), U32, O);

        let ua_ptr = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(u),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        b.effect(e, OpKind::StoreThrough { ptr: ua_ptr, v }, O);

        let ub2_ptr = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(u),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let ub2 = b.op(e, OpKind::Deref(ub2_ptr), U32, O);
        let sum = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: ub1,
                r: ub2,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(sum)));

        let mut func = b.finish();
        assert!(
            !run(&mut func, table, None),
            "union field write must invalidate sibling field"
        );
        func.verify(table).expect("verifies");
    }
}

#[test]
fn different_bases_and_dynamic_index_always_invalidate() {
    let (interns, _, mut_ref_arr4, _, _, _, _, _, _, _) = make_disjoint_table();
    let table = &interns.types;

    // 1. Different base pointers may alias: storing `p2[0]` MUST invalidate `p1[1]`.
    {
        let mut b = builder(vec![mut_ref_arr4, mut_ref_arr4, U32], U32);
        let e = FuncBuilder::ENTRY;
        let p1 = b.param(mut_ref_arr4, O);
        let p2 = b.param(mut_ref_arr4, O);
        let v = b.param(U32, O);
        let r1_ptr = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p1),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 1,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let a = b.op(e, OpKind::Deref(r1_ptr), U32, O);
        let w2_ptr = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p2),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        b.effect(e, OpKind::StoreThrough { ptr: w2_ptr, v }, O);
        let r2_ptr = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p1),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 1,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let c = b.op(e, OpKind::Deref(r2_ptr), U32, O);
        let sum = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: a,
                r: c,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(sum)));
        let mut func = b.finish();
        assert!(
            !run(&mut func, table, None),
            "different bases must invalidate"
        );
        func.verify(table).expect("verifies");
    }

    // 2. Dynamic `Proj::Index(i)` store MUST invalidate constant-indexed load on same base.
    {
        let mut b = builder(vec![mut_ref_arr4, U32, U32], U32);
        let e = FuncBuilder::ENTRY;
        let p = b.param(mut_ref_arr4, O);
        let idx = b.param(U32, O);
        let v = b.param(U32, O);
        let r1_ptr = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 1,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let a = b.op(e, OpKind::Deref(r1_ptr), U32, O);
        let w_dyn = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p),
                path: vec![Proj::Deref, Proj::Index(idx)],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        b.effect(e, OpKind::StoreThrough { ptr: w_dyn, v }, O);
        let r2_ptr = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 1,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let c = b.op(e, OpKind::Deref(r2_ptr), U32, O);
        let sum = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: a,
                r: c,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(sum)));
        let mut func = b.finish();
        assert!(
            !run(&mut func, table, None),
            "dynamic index store must invalidate"
        );
        func.verify(table).expect("verifies");
    }
}

#[test]
fn raw_ptr_and_trailing_deref_always_invalidate() {
    let (interns, _, _, raw_mut_arr4, _, _, _, _, _, mut_ref_two_ptrs) = make_disjoint_table();
    let table = &interns.types;

    // 1. Raw pointer base (`*mut [u32; 4]`) MUST conservatively invalidate.
    {
        let mut b = builder(vec![raw_mut_arr4, U32], U32);
        let e = FuncBuilder::ENTRY;
        let raw = b.param(raw_mut_arr4, O);
        let v = b.param(U32, O);
        let r1_ptr = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(raw),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 1,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let a = b.op(e, OpKind::Deref(r1_ptr), U32, O);
        let w_ptr = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(raw),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        b.effect(e, OpKind::StoreThrough { ptr: w_ptr, v }, O);
        let r2_ptr = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(raw),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 1,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let c = b.op(e, OpKind::Deref(r2_ptr), U32, O);
        let sum = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: a,
                r: c,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(sum)));
        let mut func = b.finish();
        assert!(
            !run(&mut func, table, None),
            "raw pointer base must invalidate"
        );
        func.verify(table).expect("verifies");
    }

    // 4. Trailing `Deref` after disjoint pointer fields (`*((*s).p)` vs `*((*s).q)`) MUST
    // invalidate because `s.p` and `s.q` can point to the same address.
    {
        let mut b = builder(vec![mut_ref_two_ptrs, U32], U32);
        let e = FuncBuilder::ENTRY;
        let s = b.param(mut_ref_two_ptrs, O);
        let v = b.param(U32, O);
        let q1_ptr = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(s),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 1,
                        ty: MUT_REF_U32,
                    },
                    Proj::Deref,
                ],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let a = b.op(e, OpKind::Deref(q1_ptr), U32, O);
        let p_ptr = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(s),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: MUT_REF_U32,
                    },
                    Proj::Deref,
                ],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        b.effect(e, OpKind::StoreThrough { ptr: p_ptr, v }, O);
        let q2_ptr = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(s),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 1,
                        ty: MUT_REF_U32,
                    },
                    Proj::Deref,
                ],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let c = b.op(e, OpKind::Deref(q2_ptr), U32, O);
        let sum = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: a,
                r: c,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(sum)));
        let mut func = b.finish();
        assert!(
            !run(&mut func, table, None),
            "deref through disjoint pointer fields must invalidate"
        );
        func.verify(table).expect("verifies");
    }
}

#[test]
fn selective_retain_rollback_across_dominator_siblings() {
    let (interns, arr4, mut_ref_arr4, _, _, _, _, _, _, _) = make_disjoint_table();
    let table = &interns.types;

    // Storing `state[0]` in `then` must NOT invalidate `state[0]` in sibling `else`.
    {
        let mut b = builder(vec![mut_ref_arr4, BOOL, U32], U32);
        let e = FuncBuilder::ENTRY;
        let then_bb = b.block();
        let else_bb = b.block();
        let state = b.param(mut_ref_arr4, O);
        let cond = b.param(BOOL, O);
        let v = b.param(U32, O);

        let p0 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(state),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let e0 = b.op(e, OpKind::Deref(p0), U32, O);
        b.terminate(
            e,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, else_bb)],
                default: BlockTarget::bare(then_bb),
            },
        );

        let wp0 = b.op(
            then_bb,
            OpKind::BorrowView {
                root: Root::Value(state),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        b.effect(then_bb, OpKind::StoreThrough { ptr: wp0, v }, O);
        let rp0_then = b.op(
            then_bb,
            OpKind::BorrowView {
                root: Root::Value(state),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let then_val = b.op(then_bb, OpKind::Deref(rp0_then), U32, O);
        b.terminate(then_bb, RTerm::Return(Some(then_val)));

        let rp0_else = b.op(
            else_bb,
            OpKind::BorrowView {
                root: Root::Value(state),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let else_val = b.op(else_bb, OpKind::Deref(rp0_else), U32, O);
        b.terminate(else_bb, RTerm::Return(Some(else_val)));

        let before = b.finish();
        let mut after = before.clone();
        assert!(run(&mut after, table, None));
        after.verify(table).expect("post verify");
        assert_eq!(after.blocks[then_bb].term, RTerm::Return(Some(v)));
        assert_eq!(after.blocks[else_bb].term, RTerm::Return(Some(e0)));

        let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
            Err(mires_interp::Trap::Hook("unexpected".to_owned()))
        };
        let hooks = mires_interp::Hooks::new(&hook);
        let cases: Vec<mires_interp::InputCase> = [true, false]
            .into_iter()
            .map(|flag| -> mires_interp::InputCase {
                Box::new(move |heap| {
                    let id = heap.alloc(mires_interp::Value::Aggregate {
                        ty: arr4,
                        variant: 0,
                        fields: [7u128, 8, 9, 10]
                            .into_iter()
                            .map(|n| {
                                mires_interp::Value::from_int(n, mires_interp::IntWidth::W32, false)
                            })
                            .collect(),
                    });
                    vec![
                        mires_interp::Value::Ptr(mires_interp::Location::root(id)),
                        mires_interp::Value::Bool(flag),
                        mires_interp::Value::from_int(99, mires_interp::IntWidth::W32, false),
                    ]
                })
            })
            .collect();
        mires_interp::compare_funcs(&before, &after, table, &interns, &hooks, &cases)
            .expect("selective retain rollback across siblings preserves semantics");
    }
}

#[test]
fn store_to_load_forwarding_across_disjoint_const_indices() {
    let (interns, arr4, mut_ref_arr4, ..) = make_disjoint_table();
    let table = &interns.types;

    let mut b = builder(vec![mut_ref_arr4, U32, U32], U32);
    let e = FuncBuilder::ENTRY;
    let state = b.param(mut_ref_arr4, O);
    let x = b.param(U32, O);
    let y = b.param(U32, O);

    let borrow_elem = |b: &mut FuncBuilder, offset: u64, mutable: bool| {
        b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(state),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable,
            },
            if mutable { MUT_REF_U32 } else { REF_U32 },
            O,
        )
    };

    let w0 = borrow_elem(&mut b, 0, true);
    b.effect(e, OpKind::StoreThrough { ptr: w0, v: x }, O);
    // Disjoint store to `state[1]` must preserve the forwarded value of `state[0]`.
    let w1 = borrow_elem(&mut b, 1, true);
    b.effect(e, OpKind::StoreThrough { ptr: w1, v: y }, O);

    let r0 = borrow_elem(&mut b, 0, false);
    let v0 = b.op(e, OpKind::Deref(r0), U32, O);
    let r1 = borrow_elem(&mut b, 1, false);
    let v1 = b.op(e, OpKind::Deref(r1), U32, O);
    let out = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::BitXor,
            l: v0,
            r: v1,
            ty: U32,
        },
        U32,
        O,
    );
    b.terminate(e, RTerm::Return(Some(out)));

    let before = b.finish();
    before.verify(table).expect("pre verify");
    let mut after = before.clone();
    assert!(run(&mut after, table, None));
    after.verify(table).expect("post verify");
    assert!(
        after.blocks[e]
            .plain_ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::Binary { op: BinaryOp::BitXor, l, r, .. } if l == x && r == y)),
        "both reloads must forward directly to stored x and y"
    );
    assert!(
        !after.blocks[e]
            .plain_ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::Deref(_))),
        "forwarded Derefs must be rewritten in place to Copy"
    );

    let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
        Err(mires_interp::Trap::Hook("unexpected".to_owned()))
    };
    let hooks = mires_interp::Hooks::new(&hook);
    let cases: Vec<mires_interp::InputCase> = vec![Box::new(move |heap| {
        let id = heap.alloc(mires_interp::Value::Aggregate {
            ty: arr4,
            variant: 0,
            fields: [1u128, 2, 3, 4]
                .into_iter()
                .map(|n| mires_interp::Value::from_int(n, mires_interp::IntWidth::W32, false))
                .collect(),
        });
        vec![
            mires_interp::Value::Ptr(mires_interp::Location::root(id)),
            mires_interp::Value::from_int(0x1234, mires_interp::IntWidth::W32, false),
            mires_interp::Value::from_int(0xabcd, mires_interp::IntWidth::W32, false),
        ]
    })];
    mires_interp::compare_funcs(&before, &after, table, &interns, &hooks, &cases)
        .expect("store-to-load forwarding preserves semantics");
}

#[test]
fn intra_block_dse_removes_overwritten_store_through_pure_arith_and_forwarded_reads() {
    let (mut interns, arr4, mut_ref_arr4, ..) = make_disjoint_table();
    let rotl_name = interns.intern_str("rotate_left");
    let table = &interns.types;

    // 1. ChaCha-style quarter-round sequence on `&mut [u32; 4]`: store -> reload -> pure
    //    arithmetic + `rotate_left` intrinsic + disjoint store -> overwrite same slot.
    {
        let mut b = builder(vec![mut_ref_arr4, U32], U32);
        let e = FuncBuilder::ENTRY;
        let state = b.param(mut_ref_arr4, O);
        let k = b.param(U32, O);

        let borrow_elem = |b: &mut FuncBuilder, offset: u64, mutable: bool| {
            b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(state),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable,
                },
                if mutable { MUT_REF_U32 } else { REF_U32 },
                O,
            )
        };

        let r0 = borrow_elem(&mut b, 0, false);
        let a0 = b.op(e, OpKind::Deref(r0), U32, O);
        let a1 = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: a0,
                r: k,
                ty: U32,
            },
            U32,
            O,
        );
        // Store #1 to state[0] (will be overwritten below).
        let w0_1 = borrow_elem(&mut b, 0, true);
        b.effect(e, OpKind::StoreThrough { ptr: w0_1, v: a1 }, O);

        // Reload state[0] (forwarded to a1 -> rewritten to Copy(a1), does NOT block DSE).
        let r0_mid = borrow_elem(&mut b, 0, false);
        let a1_reloaded = b.op(e, OpKind::Deref(r0_mid), U32, O);

        // Disjoint store to state[1] + pure total `rotate_left` intrinsic.
        let c16 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 16,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let rot = b.op(
            e,
            OpKind::Intrinsic {
                name: rotl_name,
                types: vec![U32],
                fallback: None,
                args: vec![a1_reloaded, c16],
                track_caller: CallerLocation::NotTracked,
            },
            U32,
            O,
        );
        let w1 = borrow_elem(&mut b, 1, true);
        b.effect(e, OpKind::StoreThrough { ptr: w1, v: rot }, O);

        // Store #2 to state[0] overwrites Store #1.
        let a2 = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: a1_reloaded,
                r: rot,
                ty: U32,
            },
            U32,
            O,
        );
        let w0_2 = borrow_elem(&mut b, 0, true);
        b.effect(e, OpKind::StoreThrough { ptr: w0_2, v: a2 }, O);
        b.terminate(e, RTerm::Return(Some(a2)));

        let before = b.finish();
        before.verify(table).expect("pre verify");
        let mut after = before.clone();
        let mut witnesses = Vec::new();
        assert!(run_with_interns_and_effects(
            &mut after,
            table,
            Some(&interns),
            None,
            &mut witnesses
        ));
        after.verify(table).expect("post verify");
        witness::check_closed(&witnesses, table).expect("witnesses check");

        let store_count = after.blocks[e]
            .plain_ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::StoreThrough { .. }))
            .count();
        assert_eq!(
            store_count, 2,
            "overwritten first StoreThrough to state[0] must be eliminated (leaving state[1] and final state[0])"
        );

        let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
            Err(mires_interp::Trap::Hook("unexpected".to_owned()))
        };
        let hooks = mires_interp::Hooks::new(&hook);
        let cases: Vec<mires_interp::InputCase> = vec![Box::new(move |heap| {
            let id = heap.alloc(mires_interp::Value::Aggregate {
                ty: arr4,
                variant: 0,
                fields: [11u128, 22, 33, 44]
                    .into_iter()
                    .map(|n| mires_interp::Value::from_int(n, mires_interp::IntWidth::W32, false))
                    .collect(),
            });
            vec![
                mires_interp::Value::Ptr(mires_interp::Location::root(id)),
                mires_interp::Value::from_int(7, mires_interp::IntWidth::W32, false),
            ]
        })];
        mires_interp::compare_funcs(&before, &after, table, &interns, &hooks, &cases)
            .expect("intra-block DSE + forwarding preserves return value and final heap");
    }

    // 2. Local `Cell` initialized via Store #1, read (forwarded -> Copy), then overwritten:
    //    must verify AND run cleanly in `mires-interp` without reading uninit storage.
    {
        let mut b = builder(vec![U32, U32], U32);
        let e = FuncBuilder::ENTRY;
        let x = b.param(U32, O);
        let y = b.param(U32, O);
        let cell = b.cell(U32, true, O);
        b.effect(e, OpKind::CellAlloc(cell), O);
        let w1 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        b.effect(e, OpKind::StoreThrough { ptr: w1, v: x }, O);
        let r1 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: false,
            },
            REF_U32,
            O,
        );
        let mid = b.op(e, OpKind::Deref(r1), U32, O);
        let sum = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: mid,
                r: y,
                ty: U32,
            },
            U32,
            O,
        );
        let w2 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        b.effect(e, OpKind::StoreThrough { ptr: w2, v: sum }, O);
        let final_v = b.op(e, OpKind::CellLoad(cell), U32, O);
        b.terminate(e, RTerm::Return(Some(final_v)));

        let before = b.finish();
        before.verify(table).expect("pre verify");
        let mut after = before.clone();
        assert!(run(&mut after, table, None));
        after.verify(table).expect("post verify");
        let store_count = after.blocks[e]
            .plain_ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::StoreThrough { .. }))
            .count();
        assert_eq!(store_count, 1, "overwritten cell store must be eliminated");

        let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
            Err(mires_interp::Trap::Hook("unexpected".to_owned()))
        };
        let hooks = mires_interp::Hooks::new(&hook);
        let cases: Vec<mires_interp::InputCase> = vec![Box::new(|_| {
            vec![
                mires_interp::Value::from_int(10, mires_interp::IntWidth::W32, false),
                mires_interp::Value::from_int(32, mires_interp::IntWidth::W32, false),
            ]
        })];
        mires_interp::compare_funcs(&before, &after, table, &interns, &hooks, &cases)
            .expect("eliminated uninit cell store + forwarded Deref must not trap");
    }
}

#[test]
fn intra_block_dse_fails_closed_across_read_dynamic_index_call_div_and_raw_view() {
    let (interns, arr4, mut_ref_arr4, ..) = make_disjoint_table();
    let table = &interns.types;

    enum Barrier {
        WholeArrayRead,
        DynamicIndexRead,
        OpaqueCall,
        PanickingDiv,
        RawViewTake,
    }

    for barrier in [
        Barrier::WholeArrayRead,
        Barrier::DynamicIndexRead,
        Barrier::OpaqueCall,
        Barrier::PanickingDiv,
        Barrier::RawViewTake,
    ] {
        let mut b = builder(vec![mut_ref_arr4, U32, U32], U32);
        let e = FuncBuilder::ENTRY;
        let state = b.param(mut_ref_arr4, O);
        let idx = b.param(U32, O);
        let v2 = b.param(U32, O);

        let c1 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let w0_1 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(state),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        b.effect(e, OpKind::StoreThrough { ptr: w0_1, v: c1 }, O);

        let observed = match barrier {
            Barrier::WholeArrayRead => {
                let snap = b.op(e, OpKind::Deref(state), arr4, O);
                let p0 = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Value(snap),
                        path: vec![Proj::ConstantIndex {
                            offset: 0,
                            min_length: 4,
                            from_end: false,
                        }],
                        mutable: false,
                    },
                    REF_U32,
                    O,
                );
                b.op(e, OpKind::Deref(p0), U32, O)
            }
            Barrier::DynamicIndexRead => {
                let pd = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Value(state),
                        path: vec![Proj::Deref, Proj::Index(idx)],
                        mutable: false,
                    },
                    REF_U32,
                    O,
                );
                b.op(e, OpKind::Deref(pd), U32, O)
            }
            Barrier::OpaqueCall => b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 77,
                            },
                            instantiation: 0,
                        },
                        link_name: StrId(0),
                    },
                    args: vec![state],
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            ),
            Barrier::PanickingDiv => b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Div,
                    l: v2,
                    r: idx,
                    ty: U32,
                },
                U32,
                O,
            ),
            Barrier::RawViewTake => {
                let raw = b.op(
                    e,
                    OpKind::RawView {
                        root: Root::Value(state),
                        path: vec![
                            Proj::Deref,
                            Proj::ConstantIndex {
                                offset: 0,
                                min_length: 4,
                                from_end: false,
                            },
                        ],
                        mutable: false,
                    },
                    REF_U32,
                    O,
                );
                b.op(e, OpKind::Deref(raw), U32, O)
            }
        };

        let w0_2 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(state),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        b.effect(e, OpKind::StoreThrough { ptr: w0_2, v: v2 }, O);
        b.terminate(e, RTerm::Return(Some(observed)));

        let mut func = b.finish();
        func.verify(table).expect("pre verify");
        let _ = run(&mut func, table, None);
        func.verify(table).expect("post verify");
        let store_count = func.blocks[e]
            .plain_ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::StoreThrough { .. }))
            .count();
        assert_eq!(
            store_count, 2,
            "DSE must fail closed and preserve both StoreThrough ops across barrier"
        );
    }
}

#[test]
fn gvn_propagates_dominated_eq_and_ne_scalar_constants() {
    let table = make_table();

    // 1. Switch on `Ne(x, 4)`: the false (`0`) arm dominates `return x` -> substitutes `c4`,
    //    while the true (`1`) arm must keep `x`.
    let mut b = builder(vec![U32], U32);
    let e = FuncBuilder::ENTRY;
    let eq_bb = b.block();
    let ne_bb = b.block();
    let x = b.param(U32, O);
    let c4 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 4,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    let is_ne = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Ne,
            l: x,
            r: c4,
            ty: U32,
        },
        BOOL,
        O,
    );
    b.terminate(
        e,
        RTerm::Switch {
            scrut: is_ne,
            scrut_ty: BOOL,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget::new(eq_bb, vec![]),
            }],
            default: BlockTarget::new(ne_bb, vec![]),
        },
    );
    b.terminate(eq_bb, RTerm::Return(Some(x)));
    b.terminate(ne_bb, RTerm::Return(Some(x)));

    let mut func = b.finish();
    func.verify(&table).expect("pre verify");
    let changed = run(&mut func, &table, None);
    assert!(changed, "GVN must substitute dominated Ne==false constant");
    func.verify(&table).expect("post verify");
    assert_eq!(func.blocks[eq_bb].term, RTerm::Return(Some(c4)));
    assert_eq!(func.blocks[ne_bb].term, RTerm::Return(Some(x)));

    // 2. Plain `Assert(Eq(x, 4), expected: true)` dominates subsequent uses of `x`.
    let mut b2 = builder(vec![U32], U32);
    let e2 = FuncBuilder::ENTRY;
    let x2 = b2.param(U32, O);
    let c4_2 = b2.op(
        e2,
        OpKind::Const(ConstTree::Scalar {
            bits: 4,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    let is_eq = b2.op(
        e2,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: x2,
            r: c4_2,
            ty: U32,
        },
        BOOL,
        O,
    );
    b2.effect(
        e2,
        OpKind::Assert {
            cond: is_eq,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: c4_2,
                index: x2,
            },
            track_caller: CallerLocation::NotTracked,
        },
        O,
    );
    b2.terminate(e2, RTerm::Return(Some(x2)));

    let mut func2 = b2.finish();
    func2.verify(&table).expect("pre verify");
    assert!(run(&mut func2, &table, None));
    func2.verify(&table).expect("post verify");
    assert_eq!(func2.blocks[e2].term, RTerm::Return(Some(c4_2)));
}

const JS_STRING_TY: TypeId = TypeId(30);
const U16_TY: TypeId = TypeId(31);
const U64_TY: TypeId = TypeId(32);
const JS_OBJECT_TY: TypeId = TypeId(33);
const JS_VALUE_TY: TypeId = TypeId(34);

struct PureJsStringFixture {
    interns: Interns,
    len_bytes: crate::jir::interns::BytesId,
    cc_bytes: crate::jir::interns::BytesId,
    len_link: crate::jir::interns::StrId,
    cc_link: crate::jir::interns::StrId,
}

impl PureJsStringFixture {
    fn new() -> Self {
        use crate::descriptor::{Descriptor, JsOp, MemberRoot, ReturnKind};

        let mut interns = Interns::new();
        interns.types = make_table();
        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let align2 = std::num::NonZeroU64::new(2).unwrap();
        let align8 = std::num::NonZeroU64::new(8).unwrap();

        let mut u16_js = base_js(U16_TY);
        u16_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W16,
        });
        interns.types.insert(TypeDescriptor {
            id: U16_TY,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            layout: LayoutFacts::sized(2, align2),
            js: u16_js,
        });
        let mut u64_js = base_js(U64_TY);
        u64_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W64,
        });
        interns.types.insert(TypeDescriptor {
            id: U64_TY,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            layout: LayoutFacts::sized(8, align8),
            js: u64_js,
        });
        for (ty_id, bk, hash) in [
            (JS_STRING_TY, StructBoundaryKind::JsString, 300u64),
            (JS_OBJECT_TY, StructBoundaryKind::JsObject, 301u64),
            (JS_VALUE_TY, StructBoundaryKind::HostAny, 302u64),
        ] {
            let name = interns.intern_str("Host");
            interns.types.insert(TypeDescriptor {
                id: ty_id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            boundary_kind: bk,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, align4),
                js: base_js(ty_id),
            });
        }

        let len_desc = Descriptor {
            op: JsOp::Get {
                root: MemberRoot::Argument,
                return_kind: ReturnKind::Plain,
            },
            name: "length".to_owned(),
            slots: BTreeMap::new(),
        }
        .encode();
        let cc_desc = Descriptor {
            op: JsOp::Method {
                root: MemberRoot::Argument,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "charCodeAt".to_owned(),
            slots: BTreeMap::new(),
        }
        .encode();
        let len_body = len_desc
            .strip_prefix(crate::descriptor::PREFIX)
            .expect("descriptor prefix");
        let cc_body = cc_desc
            .strip_prefix(crate::descriptor::PREFIX)
            .expect("descriptor prefix");
        let len_bytes = interns.intern_bytes(len_body.as_bytes());
        let cc_bytes = interns.intern_bytes(cc_body.as_bytes());
        let len_link = interns.intern_str("string_len");
        let cc_link = interns.intern_str("string_char_code_at");

        Self {
            interns,
            len_bytes,
            cc_bytes,
            len_link,
            cc_link,
        }
    }

    fn extern_call(
        bytes_id: crate::jir::interns::BytesId,
        link_name: crate::jir::interns::StrId,
        args: Vec<ValueId>,
    ) -> OpKind {
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 310,
                    },
                    instantiation: 0,
                },
                link_name,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Extern(bytes_id)),
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "unit test builds positive and negative JS-string GVN bounds-folding fixtures"
)]
fn pure_js_string_gvn_folds_redundant_bounds_and_sweeps_dead_char_code_at() {
    let fx = PureJsStringFixture::new();
    let interns = &fx.interns;

    // Positive case: `z = s.len(); if i < z { *slot = i; if i < s.len() { s.charCodeAt(i) + s.charCodeAt(i); dead s.charCodeAt(0); } }`
    let mut b = builder(vec![JS_STRING_TY, U32, MUT_REF_U32], U32);
    let entry = FuncBuilder::ENTRY;
    let then_bb = b.block();
    let else_bb = b.block();
    let hit_bb = b.block();
    let dead_bb = b.block();

    let s = b.param(JS_STRING_TY, O);
    let i = b.param(U32, O);
    let slot = b.param(MUT_REF_U32, O);

    let z = b.op(
        entry,
        PureJsStringFixture::extern_call(fx.len_bytes, fx.len_link, vec![s]),
        U32,
        O,
    );
    let c1 = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: i,
            r: z,
            ty: U32,
        },
        BOOL,
        O,
    );
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: c1,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(1, then_bb)],
            default: BlockTarget::bare(else_bb),
        },
    );

    b.effect(then_bb, OpKind::StoreThrough { ptr: slot, v: i }, O);
    let len2 = b.op(
        then_bb,
        PureJsStringFixture::extern_call(fx.len_bytes, fx.len_link, vec![s]),
        U32,
        O,
    );
    let c2 = b.op(
        then_bb,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: i,
            r: len2,
            ty: U32,
        },
        BOOL,
        O,
    );
    b.terminate(
        then_bb,
        RTerm::Switch {
            scrut: c2,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(1, hit_bb)],
            default: BlockTarget::bare(dead_bb),
        },
    );

    let cu1 = b.op(
        hit_bb,
        PureJsStringFixture::extern_call(fx.cc_bytes, fx.cc_link, vec![s, i]),
        U16_TY,
        O,
    );
    let cu2 = b.op(
        hit_bb,
        PureJsStringFixture::extern_call(fx.cc_bytes, fx.cc_link, vec![s, i]),
        U16_TY,
        O,
    );
    let zero = b.op(
        hit_bb,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    let _dead_cu = b.op(
        hit_bb,
        PureJsStringFixture::extern_call(fx.cc_bytes, fx.cc_link, vec![s, zero]),
        U16_TY,
        O,
    );
    let sum_u16 = b.op(
        hit_bb,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: cu1,
            r: cu2,
            ty: U16_TY,
        },
        U16_TY,
        O,
    );
    let sum_u32 = b.op(
        hit_bb,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: sum_u16,
            from: U16_TY,
            to: U32,
        },
        U32,
        O,
    );
    let one = b.op(
        hit_bb,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    let next_i = b.op(
        hit_bb,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: i,
            r: one,
            ty: U32,
        },
        U32,
        O,
    );
    let ret_val = b.op(
        hit_bb,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: sum_u32,
            r: next_i,
            ty: U32,
        },
        U32,
        O,
    );
    b.terminate(hit_bb, RTerm::Return(Some(ret_val)));

    let dead_const = b.op(
        dead_bb,
        OpKind::Const(ConstTree::Scalar {
            bits: 99,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    b.terminate(dead_bb, RTerm::Return(Some(dead_const)));

    let zero_else = b.op(
        else_bb,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    b.terminate(else_bb, RTerm::Return(Some(zero_else)));

    let mut func = b.finish();
    func.verify(&interns.types).expect("pre-GVN verifies");

    // Verify range SMI analysis proves `i + 1` under `i < s.len()` fits in `[0, i32::MAX]`.
    let smi_vals = range::nonneg_i31_u32_values(&func, &interns.types, interns, None);
    assert!(
        smi_vals.contains(&next_i),
        "i + 1 under i < JsString::len() must be proven non-negative i31"
    );

    let mut witnesses = Vec::new();
    assert!(run_with_interns_and_effects(
        &mut func,
        &interns.types,
        Some(interns),
        None,
        &mut witnesses,
    ));
    func.verify(&interns.types).expect("post-GVN verifies");
    witness::check_closed(&witnesses, &interns.types).expect("GVN BranchFold witness verifies");

    // Inner redundant `i < s.len()` switch must fold directly into `Goto(hit_bb)`.
    assert_eq!(
        func.blocks[then_bb].term,
        RTerm::Goto(BlockTarget::bare(hit_bb))
    );
    assert!(
        func.blocks[hit_bb].plain_ops.iter().any(|op| matches!(
            op.kind,
            OpKind::Binary {
                op: BinaryOp::Add,
                l,
                r,
                ..
            } if l == cu1 && r == cu1
        )),
        "duplicate JsString::charCodeAt must be GVN-substituted"
    );

    // DCE sweeps dead `len2`, dead `cu2`, dead `charCodeAt(0)`, and dead `dead_bb`.
    let mut fresh_cache = crate::opt::copy_elide::FreshOwnedTypeCache::default();
    let mut dce_ws = dce::DceWorkspace::default();
    let mut dce_witnesses = Vec::new();
    dce::run_scoped_with_workspace_and_interns(
        &mut func,
        dce::DceRunEnv {
            table: &interns.types,
            interns: Some(interns),
            options: dce::Options::default(),
            scope: dce::DceScope::default(),
        },
        &mut fresh_cache,
        &mut dce_witnesses,
        &mut dce_ws,
    );
    func.verify(&interns.types).expect("post-DCE verifies");
    let host_calls = func
        .blocks
        .iter()
        .flat_map(|blk| blk.all_ops())
        .filter(|op| {
            matches!(
                op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Host(_),
                    ..
                }
            )
        })
        .count();
    assert_eq!(
        host_calls, 2,
        "only one JsString::len and one live JsString::charCodeAt should remain after GVN+DCE"
    );

    // Effects analysis classifies a pure JsString::len + charCodeAt body as Const, !may_unwind.
    let mut pure_b = builder(vec![JS_STRING_TY, U32], U16_TY);
    let pe = FuncBuilder::ENTRY;
    let ps = pure_b.param(JS_STRING_TY, O);
    let pi = pure_b.param(U32, O);
    let _pl = pure_b.op(
        pe,
        PureJsStringFixture::extern_call(fx.len_bytes, fx.len_link, vec![ps]),
        U32,
        O,
    );
    let pc = pure_b.op(
        pe,
        PureJsStringFixture::extern_call(fx.cc_bytes, fx.cc_link, vec![ps, pi]),
        U16_TY,
        O,
    );
    pure_b.terminate(pe, RTerm::Return(Some(pc)));
    let pure_func = pure_b.finish();
    let mut funcs_map: BTreeMap<JsName, Result<Func, crate::jir::decline::Decline>> =
        BTreeMap::new();
    let pure_name = JsName::new("pure_js_str".to_owned());
    funcs_map.insert(pure_name.clone(), Ok(pure_func));
    let mut interns_map = BTreeMap::new();
    interns_map.insert(pure_name.clone(), interns);
    let cg = callgraph::build(&funcs_map, &interns_map);
    let summaries = effects::compute(&funcs_map, &interns_map, &cg);
    let sum = summaries.usable(&pure_name).expect("pure summary");
    assert_eq!(sum.purity, effects::Purity::Const);
    assert!(!sum.may_unwind);
}

#[test]
fn non_js_string_and_bigint_index_extern_ops_fail_closed_in_gvn_dce_and_effects() {
    let fx = PureJsStringFixture::new();
    let interns = &fx.interns;
    let mut fresh_cache = crate::opt::copy_elide::FreshOwnedTypeCache::default();

    // Negative tests: JsObject/JsValue `get("length")` must fail closed in effects, GVN, and DCE.
    for bad_ty in [JS_OBJECT_TY, JS_VALUE_TY] {
        let mut nb = builder(vec![bad_ty], U32);
        let ne = FuncBuilder::ENTRY;
        let obj = nb.param(bad_ty, O);
        let l1 = nb.op(
            ne,
            PureJsStringFixture::extern_call(fx.len_bytes, fx.len_link, vec![obj]),
            U32,
            O,
        );
        let l2 = nb.op(
            ne,
            PureJsStringFixture::extern_call(fx.len_bytes, fx.len_link, vec![obj]),
            U32,
            O,
        );
        let _dead = nb.op(
            ne,
            PureJsStringFixture::extern_call(fx.len_bytes, fx.len_link, vec![obj]),
            U32,
            O,
        );
        let sum = nb.op(
            ne,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: l1,
                r: l2,
                ty: U32,
            },
            U32,
            O,
        );
        nb.terminate(ne, RTerm::Return(Some(sum)));
        let mut bad_func = nb.finish();

        let mut f_map = BTreeMap::new();
        let b_name = JsName::new("bad_host".to_owned());
        f_map.insert(b_name.clone(), Ok(bad_func.clone()));
        let mut i_map = BTreeMap::new();
        i_map.insert(b_name.clone(), interns);
        let bad_cg = callgraph::build(&f_map, &i_map);
        let bad_sums = effects::compute(&f_map, &i_map, &bad_cg);
        assert_eq!(
            bad_sums.get(&b_name).unwrap().as_summary().purity,
            effects::Purity::Effect,
            "get(\"length\") on {bad_ty:?} must stay Effect"
        );

        let mut bad_w = Vec::new();
        assert!(!run_with_interns_and_effects(
            &mut bad_func,
            &interns.types,
            Some(interns),
            None,
            &mut bad_w,
        ));
        let mut bad_ws = dce::DceWorkspace::default();
        dce::run_scoped_with_workspace_and_interns(
            &mut bad_func,
            dce::DceRunEnv {
                table: &interns.types,
                interns: Some(interns),
                options: dce::Options::default(),
                scope: dce::DceScope::default(),
            },
            &mut fresh_cache,
            &mut bad_w,
            &mut bad_ws,
        );
        let remaining = bad_func.blocks[ne]
            .plain_ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::Call { .. }))
            .count();
        assert_eq!(
            remaining, 3,
            "DCE must NOT delete get(\"length\") on non-JsString receiver {bad_ty:?}"
        );
    }

    // Negative: `charCodeAt` with BigInt (`u64`) or `JsValue` index must NOT be pure.
    for bad_idx_ty in [U64_TY, JS_VALUE_TY] {
        let mut nb = builder(vec![JS_STRING_TY, bad_idx_ty], U16_TY);
        let ne = FuncBuilder::ENTRY;
        let str_v = nb.param(JS_STRING_TY, O);
        let idx_v = nb.param(bad_idx_ty, O);
        let c1 = nb.op(
            ne,
            PureJsStringFixture::extern_call(fx.cc_bytes, fx.cc_link, vec![str_v, idx_v]),
            U16_TY,
            O,
        );
        let c2 = nb.op(
            ne,
            PureJsStringFixture::extern_call(fx.cc_bytes, fx.cc_link, vec![str_v, idx_v]),
            U16_TY,
            O,
        );
        let sum = nb.op(
            ne,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: c1,
                r: c2,
                ty: U16_TY,
            },
            U16_TY,
            O,
        );
        nb.terminate(ne, RTerm::Return(Some(sum)));
        let mut bad_func = nb.finish();
        let mut bad_w = Vec::new();
        assert!(
            !run_with_interns_and_effects(
                &mut bad_func,
                &interns.types,
                Some(interns),
                None,
                &mut bad_w,
            ),
            "charCodeAt with non-Number index {bad_idx_ty:?} must NOT GVN"
        );
    }
}

#[test]
fn has_gvn_work_triggers_on_exactly_two_binary_ops() {
    let mut table = make_table();
    const TUPLE_U32_U32: TypeId = TypeId(100);
    let mut tup_js = base_js(TUPLE_U32_U32);
    tup_js.is_indirect = true;
    tup_js.needs_clone = true;
    table.insert(TypeDescriptor {
        id: TUPLE_U32_U32,
        name: None,
        kind: TypeKind::Tuple(vec![U32, U32]),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: tup_js,
    });

    let mut b = builder(vec![U32, U32], TUPLE_U32_U32);
    let entry = FuncBuilder::ENTRY;
    let x = b.param(U32, O);
    let y = b.param(U32, O);
    let s1 = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x,
            r: y,
            ty: U32,
        },
        U32,
        O,
    );
    let s2 = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x,
            r: y,
            ty: U32,
        },
        U32,
        O,
    );
    let agg = b.op(
        entry,
        OpKind::Aggregate {
            ty: TUPLE_U32_U32,
            variant: 0,
            active_field: None,
            fields: vec![s1, s2],
        },
        TUPLE_U32_U32,
        O,
    );
    b.terminate(entry, RTerm::Return(Some(agg)));
    let mut func = b.finish();

    assert!(has_gvn_work(&func, &table));
    assert!(run(&mut func, &table, None));
    let agg_fields = func.blocks[entry]
        .plain_ops
        .iter()
        .find_map(|op| match &op.kind {
            OpKind::Aggregate { fields, .. } => Some(fields.as_slice()),
            _ => None,
        })
        .expect("aggregate must remain");
    assert_eq!(
        agg_fields,
        &[s1, s1],
        "exactly two identical binary ops must CSE s2 into s1"
    );
}

#[test]
fn dse_refuses_dynamic_index_opaque_and_zst_stores() {
    let mut table = make_table();
    let align4 = std::num::NonZeroU64::new(4).unwrap();
    const ARR_U32: TypeId = TypeId(101);
    const OPAQUE: TypeId = TypeId(102);
    const MUT_REF_OPAQUE: TypeId = TypeId(103);
    const UNIT: TypeId = TypeId(104);
    const MUT_REF_UNIT: TypeId = TypeId(105);

    let mut arr_js = base_js(ARR_U32);
    arr_js.is_indirect = true;
    arr_js.needs_clone = true;
    table.insert(TypeDescriptor {
        id: ARR_U32,
        name: None,
        kind: TypeKind::Array {
            element: U32,
            length: 4,
        },
        layout: LayoutFacts::sized(16, align4),
        js: arr_js,
    });
    table.insert(TypeDescriptor {
        id: OPAQUE,
        name: None,
        kind: TypeKind::Opaque,
        layout: LayoutFacts::sized(4, align4),
        js: base_js(OPAQUE),
    });
    let mut mut_opq_js = base_js(MUT_REF_OPAQUE);
    mut_opq_js.shape = JsShape::Pointer(PointerForm::Slot);
    table.insert(TypeDescriptor {
        id: MUT_REF_OPAQUE,
        name: None,
        kind: TypeKind::Reference {
            pointee: OPAQUE,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, align4),
        js: mut_opq_js,
    });
    table.insert(TypeDescriptor {
        id: UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::MIN),
        js: base_js(UNIT),
    });
    let mut mut_unit_js = base_js(MUT_REF_UNIT);
    mut_unit_js.shape = JsShape::Pointer(PointerForm::Slot);
    table.insert(TypeDescriptor {
        id: MUT_REF_UNIT,
        name: None,
        kind: TypeKind::Reference {
            pointee: UNIT,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, align4),
        js: mut_unit_js,
    });

    // 1. Dynamic index path (`!is_dse_const_path`) with `exact_typed == true` must not DSE.
    {
        let mut b = builder(vec![U32, U32, U32], UNIT);
        let entry = FuncBuilder::ENTRY;
        let idx = b.param(U32, O);
        let v1 = b.param(U32, O);
        let v2 = b.param(U32, O);
        let cell = b.cell(ARR_U32, false, O);
        let p1 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![Proj::Index(idx)],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        b.effect(entry, OpKind::StoreThrough { ptr: p1, v: v1 }, O);
        let p2 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![Proj::Index(idx)],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        b.effect(entry, OpKind::StoreThrough { ptr: p2, v: v2 }, O);
        let u = b.op(entry, OpKind::Const(ConstTree::Unit), UNIT, O);
        b.terminate(entry, RTerm::Return(Some(u)));
        let mut func = b.finish();
        run(&mut func, &table, None);
        let stores = func.blocks[entry]
            .plain_ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::StoreThrough { .. }))
            .count();
        assert_eq!(stores, 2, "dynamic-index stores must not be DSE'd");
    }

    // 2. Opaque pointee (`exact_typed == false`, `!is_zst`, const path) must not DSE.
    {
        let mut b = builder(vec![OPAQUE, OPAQUE], UNIT);
        let entry = FuncBuilder::ENTRY;
        let o1 = b.param(OPAQUE, O);
        let o2 = b.param(OPAQUE, O);
        let cell = b.cell(OPAQUE, false, O);
        let p = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            MUT_REF_OPAQUE,
            O,
        );
        b.effect(entry, OpKind::StoreThrough { ptr: p, v: o1 }, O);
        b.effect(entry, OpKind::StoreThrough { ptr: p, v: o2 }, O);
        let u = b.op(entry, OpKind::Const(ConstTree::Unit), UNIT, O);
        b.terminate(entry, RTerm::Return(Some(u)));
        let mut func = b.finish();
        run(&mut func, &table, None);
        let stores = func.blocks[entry]
            .plain_ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::StoreThrough { .. }))
            .count();
        assert_eq!(stores, 2, "opaque-typed stores must not be DSE'd");
    }

    // 3. ZST place (`exact_typed == true`, `is_zst == true`, const path) must not DSE.
    {
        let mut b = builder(vec![], UNIT);
        let entry = FuncBuilder::ENTRY;
        let cell = b.cell(UNIT, false, O);
        let p = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            MUT_REF_UNIT,
            O,
        );
        let u1 = b.op(entry, OpKind::Const(ConstTree::Unit), UNIT, O);
        let u2 = b.op(entry, OpKind::Const(ConstTree::Unit), UNIT, O);
        b.effect(entry, OpKind::StoreThrough { ptr: p, v: u1 }, O);
        b.effect(entry, OpKind::StoreThrough { ptr: p, v: u2 }, O);
        b.terminate(entry, RTerm::Return(Some(u2)));
        let mut func = b.finish();
        run(&mut func, &table, None);
        let stores = func.blocks[entry]
            .plain_ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::StoreThrough { .. }))
            .count();
        assert_eq!(stores, 2, "ZST stores must not be DSE'd");
    }
}

#[test]
fn deref_gvn_refuses_mutated_result_and_non_cse_aggregate_result() {
    let table = make_table();

    // 1. `is_mutated(res) == true` with scalar CSE type (`U32`) must not forward `v2 -> v1`.
    {
        let mut b = builder(vec![REF_U32, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let p = b.param(REF_U32, O);
        let replacement = b.param(U32, O);
        let v1 = b.op(entry, OpKind::Deref(p), U32, O);
        let v2 = b.op(entry, OpKind::Deref(p), U32, O);
        let v2_mut = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(v2),
                path: Vec::new(),
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: v2_mut,
                v: replacement,
            },
            O,
        );
        let sum = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: v1,
                r: v2,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));
        let mut func = b.finish();
        run(&mut func, &table, None);
        let deref_count = func.blocks[entry]
            .plain_ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::Deref(_)))
            .count();
        assert_eq!(
            deref_count, 2,
            "mutated Deref result must never be forwarded to an earlier Deref"
        );
    }

    // 2. `!is_mutated(res)` with non-CSE aggregate (`HOLDER`) must not forward `h2 -> h1`.
    {
        let mut b = builder(vec![REF_HOLDER], HOLDER);
        let entry = FuncBuilder::ENTRY;
        let p = b.param(REF_HOLDER, O);
        let _h1 = b.op(entry, OpKind::Deref(p), HOLDER, O);
        let h2 = b.op(entry, OpKind::Deref(p), HOLDER, O);
        b.terminate(entry, RTerm::Return(Some(h2)));
        let mut func = b.finish();
        assert!(
            !run(&mut func, &table, None),
            "non-CSE aggregate Deref must not be forwarded"
        );
        let deref_count = func.blocks[entry]
            .plain_ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::Deref(_)))
            .count();
        assert_eq!(deref_count, 2);
    }
}

#[test]
fn normalize_place_path_guards_from_end_const_index_bounds() {
    let mut table = make_table();
    const ARR4_U32: TypeId = TypeId(106);
    let mut arr_js = base_js(ARR4_U32);
    arr_js.is_indirect = true;
    arr_js.needs_clone = true;
    table.insert(TypeDescriptor {
        id: ARR4_U32,
        name: None,
        kind: TypeKind::Array {
            element: U32,
            length: 4,
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
        js: arr_js,
    });

    let mut b = builder(vec![ARR4_U32], U32);
    let entry = FuncBuilder::ENTRY;
    let arr = b.param(ARR4_U32, O);
    let z = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    b.terminate(entry, RTerm::Return(Some(z)));
    let func = b.finish();
    let root = PlaceRoot::Value(arr);

    // `offset == 0` with `from_end: true` is out-of-range and must NOT normalize to `offset = 4`.
    let mut zero_path = vec![ProjKey::ConstIndex {
        offset: 0,
        from_end: true,
    }];
    normalize_place_path(&func, &table, root, &mut zero_path);
    assert_eq!(
        zero_path,
        vec![ProjKey::ConstIndex {
            offset: 0,
            from_end: true,
        }]
    );

    // `offset > length` with `from_end: true` must NOT underflow or normalize.
    let mut oob_path = vec![ProjKey::ConstIndex {
        offset: 5,
        from_end: true,
    }];
    normalize_place_path(&func, &table, root, &mut oob_path);
    assert_eq!(
        oob_path,
        vec![ProjKey::ConstIndex {
            offset: 5,
            from_end: true,
        }]
    );

    // Boundary in-range offsets `1` and `length` normalize to `3` and `0`.
    let mut last_path = vec![ProjKey::ConstIndex {
        offset: 1,
        from_end: true,
    }];
    normalize_place_path(&func, &table, root, &mut last_path);
    assert_eq!(
        last_path,
        vec![ProjKey::ConstIndex {
            offset: 3,
            from_end: false,
        }]
    );

    let mut first_path = vec![ProjKey::ConstIndex {
        offset: 4,
        from_end: true,
    }];
    normalize_place_path(&func, &table, root, &mut first_path);
    assert_eq!(
        first_path,
        vec![ProjKey::ConstIndex {
            offset: 0,
            from_end: false,
        }]
    );
}

#[test]
fn unifies_congruent_lockstep_iv_params_and_rejects_mismatched_steps() {
    let table = make_table();
    let build_loop = |init2: u128, step2: u128| {
        let mut b = builder(vec![U32], U32);
        let entry = FuncBuilder::ENTRY;
        let lim = b.param(U32, O);
        let c0 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c_init2 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: init2,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c1 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c_step2 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: step2,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );

        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let p1 = b.block_param(header, U32, O);
        let p2 = b.block_param(header, U32, O);
        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(header, vec![c0, c_init2])),
        );

        let lt = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: p1,
                r: lim,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: lt,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );

        let next1 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: p1,
                r: c1,
                ty: U32,
            },
            U32,
            O,
        );
        let next2 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: p2,
                r: c_step2,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget::new(header, vec![next1, next2])),
        );
        let ret = b.op(
            exit,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: p1,
                r: p2,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(exit, RTerm::Return(Some(ret)));
        (b.finish(), exit, p1, p2)
    };

    // Positive: identical entry args (0, 0) and identical +1 backedge steps -> unify p2 -> p1.
    let (mut f_eq, exit_eq, p1_eq, _p2_eq) = build_loop(0, 1);
    assert!(run(&mut f_eq, &table, None));
    f_eq.verify(&table).expect("unified loop verifies");
    match &f_eq.blocks[exit_eq].plain_ops[0].kind {
        OpKind::Binary {
            op: BinaryOp::BitXor,
            l,
            r,
            ..
        } => {
            assert_eq!(*l, p1_eq);
            assert_eq!(*r, p1_eq, "lockstep p2 must be substituted with p1");
        }
        other => panic!("expected BitXor, got {other:?}"),
    }

    // Negative 1: different entry args (0 vs 1) must NOT unify.
    let (mut f_init, exit_init, p1_init, p2_init) = build_loop(1, 1);
    run(&mut f_init, &table, None);
    match &f_init.blocks[exit_init].plain_ops[0].kind {
        OpKind::Binary { l, r, .. } => {
            assert_eq!((*l, *r), (p1_init, p2_init));
        }
        other => panic!("expected BitXor, got {other:?}"),
    }

    // Negative 2: different step (+1 vs +2) must NOT unify.
    let (mut f_step, exit_step, p1_step, p2_step) = build_loop(0, 2);
    run(&mut f_step, &table, None);
    match &f_step.blocks[exit_step].plain_ops[0].kind {
        OpKind::Binary { l, r, .. } => {
            assert_eq!((*l, *r), (p1_step, p2_step));
        }
        other => panic!("expected BitXor, got {other:?}"),
    }
}

#[test]
fn dominated_host_is_object_folds_host_is_null_and_branch() {
    let mut interns = Interns::new();
    let table = make_table();
    interns.types = table;
    let is_obj_sec = interns.intern_str("mires.host.isobject");
    let is_null_sec = interns.intern_str("mires.host.isnull");
    let is_obj_link = interns.intern_str("mires.host.isobject");
    let is_null_link = interns.intern_str("mires.host.isnull");

    let marker_call = |hash: u64, section, link_name, arg: ValueId| OpKind::Call {
        callee: RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            link_name,
        },
        args: vec![arg],
        track_caller: CallerLocation::None,
        semantic: CallSemantic::Host(HostPayload::Marker {
            section,
            def: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            helpers: Vec::new(),
        }),
    };

    // `if is_object(v) { if is_null(v) { return 1 } else { return 2 } } else { if is_null(v) { return 3 } else { return 4 } }`
    let mut b = builder(vec![U32], U32);
    let entry = FuncBuilder::ENTRY;
    let then_obj = b.block();
    let else_obj = b.block();
    let then_null = b.block();
    let then_nonnull = b.block();
    let else_null = b.block();
    let else_nonnull = b.block();

    let v = b.param(U32, O);
    let is_obj = b.op(entry, marker_call(501, is_obj_sec, is_obj_link, v), BOOL, O);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: is_obj,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(1, then_obj)],
            default: BlockTarget::bare(else_obj),
        },
    );

    // Inside `then_obj`: `is_null(v)` MUST fold to `false` and the switch MUST fold to `then_nonnull`.
    let null_in_obj = b.op(
        then_obj,
        marker_call(502, is_null_sec, is_null_link, v),
        BOOL,
        O,
    );
    b.terminate(
        then_obj,
        RTerm::Switch {
            scrut: null_in_obj,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(1, then_null)],
            default: BlockTarget::bare(then_nonnull),
        },
    );
    let c1 = b.op(
        then_null,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    b.terminate(then_null, RTerm::Return(Some(c1)));
    let c2 = b.op(
        then_nonnull,
        OpKind::Const(ConstTree::Scalar {
            bits: 2,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    b.terminate(then_nonnull, RTerm::Return(Some(c2)));

    // Inside `else_obj`: `v` may be null, so `is_null(v)` MUST NOT fold!
    let null_in_else = b.op(
        else_obj,
        marker_call(502, is_null_sec, is_null_link, v),
        BOOL,
        O,
    );
    b.terminate(
        else_obj,
        RTerm::Switch {
            scrut: null_in_else,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(1, else_null)],
            default: BlockTarget::bare(else_nonnull),
        },
    );
    let c3 = b.op(
        else_null,
        OpKind::Const(ConstTree::Scalar {
            bits: 3,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    b.terminate(else_null, RTerm::Return(Some(c3)));
    let c4 = b.op(
        else_nonnull,
        OpKind::Const(ConstTree::Scalar {
            bits: 4,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    b.terminate(else_nonnull, RTerm::Return(Some(c4)));

    let mut func = b.finish();
    let mut witnesses = Vec::new();
    assert!(run_with_interns_and_effects(
        &mut func,
        &interns.types,
        Some(&interns),
        None,
        &mut witnesses,
    ));
    func.verify(&interns.types)
        .expect("folded HostIsObject->!HostIsNull function verifies");
    assert!(
        matches!(
            func.blocks[then_obj].plain_ops[0].kind,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8
            })
        ),
        "dominated HostIsNull must fold to const false, got {:?}",
        func.blocks[then_obj].plain_ops[0].kind
    );
    assert!(
        matches!(
            &func.blocks[then_obj].term,
            RTerm::Goto(t) if t.block == then_nonnull
        ),
        "switch on folded HostIsNull must fold to Goto(then_nonnull), got {:?}",
        func.blocks[then_obj].term
    );
    assert!(
        matches!(func.blocks[else_obj].plain_ops[0].kind, OpKind::Call { .. })
            && matches!(func.blocks[else_obj].term, RTerm::Switch { .. }),
        "non-dominated HostIsNull in else branch must stay intact"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end ThinBorrow CSE, prefix re-rooting, and whole-slot invalidation test"
)]
fn thin_borrow_cse_and_prefix_reroot_survives_deeper_store() {
    let mut table = make_table();
    let align4 = std::num::NonZeroU64::new(4).unwrap();
    const KIND: TypeId = TypeId(40);
    const REF_MUT_KIND: TypeId = TypeId(41);
    const NODE: TypeId = TypeId(42);
    const SLICE_NODE: TypeId = TypeId(43);
    const REF_MUT_SLICE_NODE: TypeId = TypeId(44);

    let mut kind_js = base_js(KIND);
    kind_js.is_indirect = true;
    kind_js.needs_clone = true;
    table.insert(TypeDescriptor {
        id: KIND,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 40,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(40),
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(StrId(41)),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(StrId(42)),
                        ty: U32,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, align4),
        js: kind_js,
    });
    let mut ref_mut_kind_js = base_js(REF_MUT_KIND);
    ref_mut_kind_js.shape = JsShape::Pointer(PointerForm::Thin);
    table.insert(TypeDescriptor {
        id: REF_MUT_KIND,
        name: None,
        kind: TypeKind::Reference {
            pointee: KIND,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, align4),
        js: ref_mut_kind_js,
    });
    let mut node_js = base_js(NODE);
    node_js.is_indirect = true;
    node_js.needs_clone = true;
    table.insert(TypeDescriptor {
        id: NODE,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 42,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(43),
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(StrId(44)),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(StrId(45)),
                        ty: KIND,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, align4),
        js: node_js,
    });
    table.insert(TypeDescriptor {
        id: SLICE_NODE,
        name: None,
        kind: TypeKind::Slice(NODE),
        layout: LayoutFacts::default(),
        js: base_js(SLICE_NODE),
    });
    let mut slice_ref_js = base_js(REF_MUT_SLICE_NODE);
    slice_ref_js.shape = JsShape::Pointer(PointerForm::FatSlice);
    table.insert(TypeDescriptor {
        id: REF_MUT_SLICE_NODE,
        name: None,
        kind: TypeKind::Reference {
            pointee: SLICE_NODE,
            mutable: true,
        },
        layout: LayoutFacts::sized(8, align4),
        js: slice_ref_js,
    });

    // Positive: `k1 = &mut slice[idx].kind` is reused by deeper borrows before & after a deeper
    // store to `slice[idx].kind.a`, and `k2` CSEs to `k1`.
    // Negative: overwriting `slice[idx].kind` itself invalidates `k1`, so `k3` is NOT CSE'd!
    let mut b = builder(vec![REF_MUT_SLICE_NODE, U32, U32, KIND], U32);
    let entry = FuncBuilder::ENTRY;
    let slice = b.param(REF_MUT_SLICE_NODE, O);
    let idx = b.param(U32, O);
    let val = b.param(U32, O);
    let new_kind = b.param(KIND, O);

    let k1 = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(slice),
            path: vec![
                Proj::Deref,
                Proj::Index(idx),
                Proj::Field { field: 1, ty: KIND },
            ],
            mutable: true,
        },
        REF_MUT_KIND,
        O,
    );
    let p_a1 = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(slice),
            path: vec![
                Proj::Deref,
                Proj::Index(idx),
                Proj::Field { field: 1, ty: KIND },
                Proj::Field { field: 0, ty: U32 },
            ],
            mutable: false,
        },
        REF_U32,
        O,
    );
    let a1 = b.op(entry, OpKind::Deref(p_a1), U32, O);
    let p_a_mut = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(slice),
            path: vec![
                Proj::Deref,
                Proj::Index(idx),
                Proj::Field { field: 1, ty: KIND },
                Proj::Field { field: 0, ty: U32 },
            ],
            mutable: true,
        },
        MUT_REF_U32,
        O,
    );
    b.effect(
        entry,
        OpKind::StoreThrough {
            ptr: p_a_mut,
            v: val,
        },
        O,
    );
    let p_b = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(slice),
            path: vec![
                Proj::Deref,
                Proj::Index(idx),
                Proj::Field { field: 1, ty: KIND },
                Proj::Field { field: 1, ty: U32 },
            ],
            mutable: true,
        },
        MUT_REF_U32,
        O,
    );
    let b1 = b.op(entry, OpKind::Deref(p_b), U32, O);
    let k2 = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(slice),
            path: vec![
                Proj::Deref,
                Proj::Index(idx),
                Proj::Field { field: 1, ty: KIND },
            ],
            mutable: true,
        },
        REF_MUT_KIND,
        O,
    );
    // Overwrite the whole `kind` slot itself -> MUST invalidate `ThinBorrow` `k1`.
    b.effect(
        entry,
        OpKind::StoreThrough {
            ptr: k2,
            v: new_kind,
        },
        O,
    );
    let k3 = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(slice),
            path: vec![
                Proj::Deref,
                Proj::Index(idx),
                Proj::Field { field: 1, ty: KIND },
            ],
            mutable: true,
        },
        REF_MUT_KIND,
        O,
    );
    let p_a2 = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(k3),
            path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
            mutable: false,
        },
        REF_U32,
        O,
    );
    let a2 = b.op(entry, OpKind::Deref(p_a2), U32, O);
    let s1 = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: a1,
            r: b1,
            ty: U32,
        },
        U32,
        O,
    );
    let out = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: s1,
            r: a2,
            ty: U32,
        },
        U32,
        O,
    );
    b.terminate(entry, RTerm::Return(Some(out)));

    let mut func = b.finish();
    func.verify(&table).expect("initial verifies");
    assert!(run(&mut func, &table, None));
    func.verify(&table).expect("post-GVN verifies");

    let op_of = |v: ValueId| {
        func.blocks[entry]
            .plain_ops
            .iter()
            .find(|op| op.result == Some(v))
            .expect("op exists")
    };
    assert_eq!(
        op_of(p_a1).kind,
        OpKind::BorrowView {
            root: Root::Value(k1),
            path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
            mutable: false,
        },
        "p_a1 must re-root onto k1"
    );
    assert_eq!(
        op_of(p_b).kind,
        OpKind::BorrowView {
            root: Root::Value(k1),
            path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
            mutable: true,
        },
        "p_b must STILL re-root onto k1 across deeper field store"
    );
    // `StoreThrough` on `k2` must have been rewritten to use `k1` (since `k2` CSE'd to `k1`).
    assert!(
        func.blocks[entry].plain_ops.iter().any(|op| {
            matches!(op.kind, OpKind::StoreThrough { ptr, v } if ptr == k1 && v == new_kind)
        }),
        "k2 must CSE to k1 before whole-kind overwrite"
    );
    // After whole-kind overwrite, `p_a2` MUST still root at `k3` (NOT `k1`).
    assert_eq!(
        op_of(p_a2).kind,
        OpKind::BorrowView {
            root: Root::Value(k3),
            path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
            mutable: false,
        },
        "k3 after whole-kind overwrite must NOT CSE to k1"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end FieldEffects positive and fail-closed GVN regression test"
)]
fn field_effects_preserves_immutable_fields_disjoint_vec_reads_and_fails_closed() {
    use crate::analysis::field_effects::{FieldEffects, FnEffectSummary, VecResizeEffect};
    use crate::jir::semantic::StandardOperation;
    use crate::jir::types::{FloatWidth, HeapAllocator, StructCandidate};

    let mut interns = Interns::new();
    for desc in make_table().iter() {
        interns.intern_type(desc.clone());
    }
    let align4 = std::num::NonZeroU64::new(4).unwrap();
    const F64: TypeId = TypeId(50);
    const VEC_A: TypeId = TypeId(51);
    const REF_VEC_A: TypeId = TypeId(52);
    const VEC_B: TypeId = TypeId(53);
    const INNER: TypeId = TypeId(54);
    const REF_INNER: TypeId = TypeId(55);
    const OUTER: TypeId = TypeId(56);
    const REF_OUTER: TypeId = TypeId(57);
    const UNIT: TypeId = TypeId(58);

    let s_inner = interns.intern_str("Inner");
    let s_outer = interns.intern_str("Outer");
    let s_f0 = interns.intern_str("f0");
    let s_f1 = interns.intern_str("f1");
    let s_callee_b = interns.intern_str("resizes_vec_b");
    let s_callee_a = interns.intern_str("resizes_vec_a");
    let s_vec_a = interns.intern_str("VecA");
    let s_vec_b = interns.intern_str("VecB");

    interns.types.insert(TypeDescriptor {
        id: UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::MIN),
        js: base_js(UNIT),
    });
    interns.types.insert(TypeDescriptor {
        id: F64,
        name: None,
        kind: TypeKind::Float(FloatWidth::F64),
        layout: LayoutFacts::sized(8, align4),
        js: base_js(F64),
    });
    for (id, hash, sname) in [(VEC_A, 51u64, s_vec_a), (VEC_B, 53u64, s_vec_b)] {
        let mut js = base_js(id);
        js.is_indirect = true;
        js.needs_clone = true;
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sname,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, align4),
            js,
        });
    }
    let mut inner_js = base_js(INNER);
    inner_js.is_indirect = true;
    inner_js.needs_clone = true;
    interns.types.insert(TypeDescriptor {
        id: INNER,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 54,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_inner,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: VEC_A,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, align4),
        js: inner_js,
    });
    let mut outer_js = base_js(OUTER);
    outer_js.is_indirect = true;
    outer_js.needs_clone = true;
    interns.types.insert(TypeDescriptor {
        id: OUTER,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 56,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_outer,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: INNER,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_f1),
                        ty: U32,
                        offset: 12,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, align4),
        js: outer_js,
    });
    for (id, pointee) in [(REF_VEC_A, VEC_A), (REF_INNER, INNER), (REF_OUTER, OUTER)] {
        let mut js = base_js(id);
        js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js,
        });
    }

    let mut fe = FieldEffects::default();
    fe.closed_world = true;
    fe.has_custom_allocator = false;
    fe.slot_immutable_fields.insert((OUTER, 0));
    fe.slot_immutable_fields.insert((OUTER, 1));
    fe.value_immutable_fields.insert((OUTER, 1));
    fe.slot_immutable_fields.insert((INNER, 0));

    let mut eff_b = FnEffectSummary::empty();
    eff_b.vec_resize = VecResizeEffect::Known(BTreeSet::from([VEC_B]));
    fe.fn_effects
        .insert("resizes_vec_b".to_owned().into(), eff_b);
    let mut eff_a = FnEffectSummary::empty();
    eff_a.vec_resize = VecResizeEffect::Known(BTreeSet::from([VEC_A]));
    fe.fn_effects
        .insert("resizes_vec_a".to_owned().into(), eff_a);

    let mk_call = |hash: u64, link_name: StrId, arg: ValueId| OpKind::Call {
        callee: RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            link_name,
        },
        args: vec![arg],
        track_caller: CallerLocation::None,
        semantic: CallSemantic::Ordinary,
    };

    // Positive: across `resizes_vec_b`, `Outer.id` (value-immutable), `Outer.inner`
    // (slot-immutable ThinBorrow), `NativeVecAsSlice(vec_a)`, `PtrMetadata` <-> `VecLen`,
    // and float `Div` all CSE; integer `Div` does NOT CSE.
    {
        let mut b = builder(vec![REF_OUTER, F64, F64, U32, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let outer = b.param(REF_OUTER, O);
        let fx = b.param(F64, O);
        let fy = b.param(F64, O);
        let ix = b.param(U32, O);
        let iy = b.param(U32, O);

        let p_id1 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(outer),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let id1 = b.op(entry, OpKind::Deref(p_id1), U32, O);
        let inner1 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(outer),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: INNER,
                    },
                ],
                mutable: false,
            },
            REF_INNER,
            O,
        );
        let va1 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(inner1),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: VEC_A,
                    },
                ],
                mutable: false,
            },
            REF_VEC_A,
            O,
        );
        let slice1 = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 201,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![va1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            REF_SLICE_U32,
            O,
        );
        let len1 = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice1,
                ty: REF_SLICE_U32,
            },
            U32,
            O,
        );
        let fdiv1 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Div,
                l: fx,
                r: fy,
                ty: F64,
            },
            F64,
            O,
        );
        let idiv1 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Div,
                l: ix,
                r: iy,
                ty: U32,
            },
            U32,
            O,
        );
        // Call that only resizes VecB (NOT VecA).
        b.effect(entry, mk_call(301, s_callee_b, outer), O);

        let p_id2 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(outer),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let id2 = b.op(entry, OpKind::Deref(p_id2), U32, O);
        let inner2 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(outer),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: INNER,
                    },
                ],
                mutable: false,
            },
            REF_INNER,
            O,
        );
        let va2 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(inner2),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: VEC_A,
                    },
                ],
                mutable: false,
            },
            REF_VEC_A,
            O,
        );
        let len2 = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 202,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![va2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            U32,
            O,
        );
        let fdiv2 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Div,
                l: fx,
                r: fy,
                ty: F64,
            },
            F64,
            O,
        );
        let idiv2 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Div,
                l: ix,
                r: iy,
                ty: U32,
            },
            U32,
            O,
        );
        let fsum = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: fdiv1,
                r: fdiv2,
                ty: F64,
            },
            F64,
            O,
        );
        let f_as_u32 = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::FloatToInt,
                v: fsum,
                from: F64,
                to: U32,
            },
            U32,
            O,
        );
        let s1 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: id1,
                r: id2,
                ty: U32,
            },
            U32,
            O,
        );
        let s2 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: len1,
                r: len2,
                ty: U32,
            },
            U32,
            O,
        );
        let s3 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: idiv1,
                r: idiv2,
                ty: U32,
            },
            U32,
            O,
        );
        let s4 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: s1,
                r: s2,
                ty: U32,
            },
            U32,
            O,
        );
        let s5 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: s3,
                r: f_as_u32,
                ty: U32,
            },
            U32,
            O,
        );
        let out = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: s4,
                r: s5,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(out)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre-GVN verifies");
        let mut witnesses = Vec::new();
        assert!(run_with_field_effects(
            &mut func,
            &interns.types,
            Some(&interns),
            None,
            Some(&fe),
            &mut witnesses,
        ));
        func.verify(&interns.types).expect("post-GVN verifies");

        let find_bin = |res: ValueId| {
            func.blocks[entry]
                .plain_ops
                .iter()
                .find(|op| op.result == Some(res))
                .expect("op exists")
                .kind
                .clone()
        };
        assert_eq!(
            find_bin(s1),
            OpKind::Binary {
                op: BinaryOp::Add,
                l: id1,
                r: id1,
                ty: U32,
            },
            "value-immutable Outer.id must CSE across resizes_vec_b"
        );
        assert_eq!(
            find_bin(s2),
            OpKind::Binary {
                op: BinaryOp::Add,
                l: len1,
                r: len1,
                ty: U32,
            },
            "VecLen(vec_a) must cross-link & CSE to PtrMetadata(NativeVecAsSlice(vec_a)) across resizes_vec_b"
        );
        assert_eq!(
            find_bin(fsum),
            OpKind::Binary {
                op: BinaryOp::Add,
                l: fdiv1,
                r: fdiv1,
                ty: F64,
            },
            "float Div must CSE"
        );
        assert_eq!(
            find_bin(s3),
            OpKind::Binary {
                op: BinaryOp::Add,
                l: idiv1,
                r: idiv2,
                ty: U32,
            },
            "integer Div must NOT CSE"
        );
    }

    // Fail-closed negative: across `resizes_vec_a`, `VecLen(vec_a)` MUST NOT CSE!
    {
        let mut b = builder(vec![REF_OUTER], U32);
        let entry = FuncBuilder::ENTRY;
        let outer = b.param(REF_OUTER, O);
        let inner1 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(outer),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: INNER,
                    },
                ],
                mutable: false,
            },
            REF_INNER,
            O,
        );
        let va1 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(inner1),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: VEC_A,
                    },
                ],
                mutable: false,
            },
            REF_VEC_A,
            O,
        );
        let len1 = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 202,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![va1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            U32,
            O,
        );
        b.effect(entry, mk_call(302, s_callee_a, outer), O);
        let len2 = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 202,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![va1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            U32,
            O,
        );
        let sum = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: len1,
                r: len2,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre-GVN verifies");
        let mut witnesses = Vec::new();
        assert!(!run_with_field_effects(
            &mut func,
            &interns.types,
            Some(&interns),
            None,
            Some(&fe),
            &mut witnesses,
        ));
        func.verify(&interns.types).expect("post-GVN verifies");
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end GVN regression test building realistic struct/enum/Vec IR tables"
)]
fn pure_int_transmute_and_tagged_enum_object_field_and_readonly_loop_vec_len_cse() {
    use crate::jir::types::{
        AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator,
        IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
        StructCandidate, StructMeta, TransparentField, TypeDescriptor, TypeKind, VariantDescriptor,
        WireEnumRepr,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::{CallSemantic, CastKind, StandardOperation};

    const O: OriginId = OriginId(0);
    const U32: TypeId = TypeId(10);
    const NONZERO_U32: TypeId = TypeId(11);
    const KIND_ENUM: TypeId = TypeId(12);
    const NODE: TypeId = TypeId(13);
    const REF_MUT_NODE: TypeId = TypeId(14);
    const REF_MUT_U32: TypeId = TypeId(15);
    const VEC_U32: TypeId = TypeId(16);
    const REF_MUT_VEC: TypeId = TypeId(17);
    const REF_VEC: TypeId = TypeId(18);
    const SLICE_U32: TypeId = TypeId(19);
    const REF_SLICE_U32: TypeId = TypeId(20);
    const BOOL: TypeId = TypeId(21);

    let mut interns = Interns::default();
    let s_buf = interns.intern_str("buf");
    let s_len = interns.intern_str("len");
    let s_kind = interns.intern_str("kind");
    let s_v0 = interns.intern_str("V0");
    let s_v1 = interns.intern_str("V1");
    let s_f0 = interns.intern_str("f0");
    let s_f1 = interns.intern_str("f1");
    let s_node = interns.intern_str("Node");
    let s_vec = interns.intern_str("Vec");
    let s_nz = interns.intern_str("NonZero");
    let align4 = std::num::NonZeroU64::new(4).unwrap();
    let align8 = std::num::NonZeroU64::new(8).unwrap();

    let u32_int = IntFacts {
        signed: false,
        width: IntWidth::W32,
    };
    interns.types.insert(TypeDescriptor {
        id: U32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Int(u32_int),
            ..JsFacts::plain(U32)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: JsFacts::plain(BOOL),
    });
    interns.types.insert(TypeDescriptor {
        id: NONZERO_U32,
        name: Some(s_nz),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 7,
                local_hash: 1,
            },
            args: vec![U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nz,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: U32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Int(u32_int),
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: U32,
            }),
            ..JsFacts::plain(U32)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: KIND_ENUM,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 7,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_v0,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: U32,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_f1),
                                ty: U32,
                                offset: 4,
                            },
                        ]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_v1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: U32,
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
        layout: LayoutFacts::sized(12, align4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(KIND_ENUM)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: NODE,
        name: Some(s_node),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 7,
                local_hash: 3,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_node,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_kind),
                    ty: KIND_ENUM,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, align4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(NODE)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: REF_MUT_NODE,
        name: None,
        kind: TypeKind::Reference {
            pointee: NODE,
            mutable: true,
        },
        layout: LayoutFacts::sized(8, align8),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..JsFacts::plain(REF_MUT_NODE)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: REF_MUT_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: true,
        },
        layout: LayoutFacts::sized(8, align8),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(REF_MUT_U32)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: VEC_U32,
        name: Some(s_vec),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 7,
                local_hash: 4,
            },
            args: vec![U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_buf),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_len),
                        ty: U32,
                        offset: 4,
                    },
                ]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, align4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(VEC_U32)
        },
    });
    for (id, mutable) in [(REF_VEC, false), (REF_MUT_VEC, true)] {
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee: VEC_U32,
                mutable,
            },
            layout: LayoutFacts::sized(8, align8),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(id)
            },
        });
    }
    interns.types.insert(TypeDescriptor {
        id: SLICE_U32,
        name: None,
        kind: TypeKind::Slice(U32),
        layout: LayoutFacts::default(),
        js: JsFacts::plain(SLICE_U32),
    });
    interns.types.insert(TypeDescriptor {
        id: REF_SLICE_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: SLICE_U32,
            mutable: false,
        },
        layout: LayoutFacts::sized(16, align8),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::FatSlice),
            ..JsFacts::plain(REF_SLICE_U32)
        },
    });

    // 1. Pure int Transmute (`NonZeroU32 -> u32`) + tagged-object enum `Field` CSE across a
    //    strictly deeper subfield `StoreThrough`.
    {
        let mut b = builder(vec![NONZERO_U32, REF_MUT_NODE], U32);
        let entry = FuncBuilder::ENTRY;
        let nz = b.param(NONZERO_U32, O);
        let node_ref = b.param(REF_MUT_NODE, O);

        let t1 = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: nz,
                from: NONZERO_U32,
                to: U32,
            },
            U32,
            O,
        );
        let t2 = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: nz,
                from: NONZERO_U32,
                to: U32,
            },
            U32,
            O,
        );
        let d1 = b.op(entry, OpKind::Deref(node_ref), NODE, O);
        let k1 = b.op(
            entry,
            OpKind::Field {
                base: d1,
                variant: None,
                field: 0,
            },
            KIND_ENUM,
            O,
        );
        let val_a = b.op(
            entry,
            OpKind::Field {
                base: k1,
                variant: Some(0),
                field: 1,
            },
            U32,
            O,
        );
        // Strictly deeper StoreThrough into `node.kind.V0.f0`: mutates inside `Kind`, NOT replacing `node.kind`.
        let p_f0 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(node_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: KIND_ENUM,
                    },
                    Proj::Downcast { variant: 0 },
                    Proj::Field { field: 0, ty: U32 },
                ],
                mutable: true,
            },
            REF_MUT_U32,
            O,
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: p_f0,
                v: val_a,
            },
            O,
        );
        let d2 = b.op(entry, OpKind::Deref(node_ref), NODE, O);
        let k2 = b.op(
            entry,
            OpKind::Field {
                base: d2,
                variant: None,
                field: 0,
            },
            KIND_ENUM,
            O,
        );
        let val_b = b.op(
            entry,
            OpKind::Field {
                base: k2,
                variant: Some(0),
                field: 0,
            },
            U32,
            O,
        );
        let s1 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: t1,
                r: t2,
                ty: U32,
            },
            U32,
            O,
        );
        let s2 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: s1,
                r: val_b,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(s2)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre-GVN verifies");
        let mut witnesses = Vec::new();
        assert!(run_with_interns_and_effects(
            &mut func,
            &interns.types,
            Some(&interns),
            None,
            &mut witnesses,
        ));
        func.verify(&interns.types).expect("post-GVN verifies");
        let op_of = |res: ValueId| {
            func.blocks[entry]
                .plain_ops
                .iter()
                .find(|op| op.result == Some(res))
                .expect("op exists")
                .kind
                .clone()
        };
        assert_eq!(
            op_of(s1),
            OpKind::Binary {
                op: BinaryOp::Add,
                l: t1,
                r: t1,
                ty: U32,
            },
            "NonZeroU32 -> u32 Transmute must CSE"
        );
        assert_eq!(
            op_of(val_b),
            OpKind::Field {
                base: k1,
                variant: Some(0),
                field: 0,
            },
            "read-only tagged-object enum Field must CSE to k1 across strictly deeper subfield StoreThrough"
        );
    }

    // 2. `Field(Deref(vec_ptr), len)` cross-links with `PtrMetadata(NativeVecAsSlice)` across
    //    a read-only loop merge (even WITHOUT `FieldEffects` and WITH a post-loop VecPush!).
    {
        let mut b = builder(vec![REF_MUT_VEC], U32);
        let entry = FuncBuilder::ENTRY;
        let v_ref = b.param(REF_MUT_VEC, O);
        let loop_hdr = b.block();
        let loop_body = b.block();
        let exit = b.block();
        let iv = b.block_param(loop_hdr, U32, O);
        let acc = b.block_param(loop_hdr, U32, O);

        let v_deref = b.op(entry, OpKind::Deref(v_ref), VEC_U32, O);
        let len_field = b.op(
            entry,
            OpKind::Field {
                base: v_deref,
                variant: None,
                field: 1,
            },
            U32,
            O,
        );
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(loop_hdr, vec![zero, zero])),
        );

        let cond = b.op(
            loop_hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: iv,
                r: len_field,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            loop_hdr,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(loop_body),
            },
        );

        let reborrow = b.op(
            loop_body,
            OpKind::BorrowView {
                root: Root::Value(v_ref),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_VEC,
            O,
        );
        let sl = b.op(
            loop_body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 7,
                            local_hash: 50,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![reborrow],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            REF_SLICE_U32,
            O,
        );
        let meta_len = b.op(
            loop_body,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: sl,
                ty: REF_SLICE_U32,
            },
            U32,
            O,
        );
        let one = b.op(
            loop_body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let next_iv = b.op(
            loop_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: iv,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        let next_acc = b.op(
            loop_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: meta_len,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            loop_body,
            RTerm::Goto(BlockTarget::new(loop_hdr, vec![next_iv, next_acc])),
        );

        // Post-loop mutation MUST NOT stop CSE inside the preceding read-only loop!
        b.effect(
            exit,
            OpKind::Call {
                callee: RCallee::Nop,
                args: vec![v_ref, acc],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecPush),
            },
            O,
        );
        b.terminate(exit, RTerm::Return(Some(acc)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre-GVN verifies");
        let mut witnesses = Vec::new();
        assert!(run_with_interns_and_effects(
            &mut func,
            &interns.types,
            Some(&interns),
            None,
            &mut witnesses,
        ));
        func.verify(&interns.types).expect("post-GVN verifies");
        let next_acc_op = func.blocks[loop_body]
            .plain_ops
            .iter()
            .find(|op| op.result == Some(next_acc))
            .expect("next_acc exists");
        assert_eq!(
            next_acc_op.kind,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: len_field,
                ty: U32,
            },
            "PtrMetadata(NativeVecAsSlice) inside read-only loop must CSE to pre-loop Vec.len field"
        );
    }
}

#[test]
fn gvn_does_not_reuse_vec_len_across_mut_len_borrow_call() {
    use crate::analysis::field_effects::{FieldEffects, FnEffectSummary, VecResizeEffect};
    use crate::jir::semantic::StandardOperation;
    use crate::jir::types::{HeapAllocator, StructCandidate};

    let mut interns = Interns::new();
    for desc in make_table().iter() {
        interns.intern_type(desc.clone());
    }
    let align4 = std::num::NonZeroU64::new(4).unwrap();
    const VEC_U32: TypeId = TypeId(60);
    const REF_MUT_VEC: TypeId = TypeId(61);
    const REF_VEC: TypeId = TypeId(62);
    const UNIT: TypeId = TypeId(63);
    const REF_MUT_U32: TypeId = TypeId(64);

    let s_vec = interns.intern_str("Vec");
    let s_len = interns.intern_str("len");
    let s_process_loop = interns.intern_str("process_loop");

    interns.types.insert(TypeDescriptor {
        id: UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::MIN),
        js: base_js(UNIT),
    });
    let mut ref_mut_u32_js = base_js(REF_MUT_U32);
    ref_mut_u32_js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(TypeDescriptor {
        id: REF_MUT_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, align4),
        js: ref_mut_u32_js,
    });
    let mut vec_js = base_js(VEC_U32);
    vec_js.is_indirect = true;
    vec_js.needs_clone = true;
    interns.types.insert(TypeDescriptor {
        id: VEC_U32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 60,
            },
            args: vec![U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_len),
                    ty: U32,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, align4),
        js: vec_js,
    });
    for (id, mutable) in [(REF_MUT_VEC, true), (REF_VEC, false)] {
        let mut js = base_js(id);
        js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee: VEC_U32,
                mutable,
            },
            layout: LayoutFacts::sized(4, align4),
            js,
        });
    }

    // Caller pattern mirroring `Vec::retain` / `dagre-dgl-rs`:
    //   len1 = VecLen(&*v)
    //   p_len = &mut (*v).len
    //   process_loop(p_len)    // writes `*p_len = 0`
    //   len2 = VecLen(&*v)
    //   return len1 + len2
    let build_caller = || {
        let mut b = builder(vec![REF_MUT_VEC], U32);
        let entry = FuncBuilder::ENTRY;
        let v_mut = b.param(REF_MUT_VEC, O);
        let v_shr1 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(v_mut),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_VEC,
            O,
        );
        let len1 = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Nop,
                args: vec![v_shr1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            U32,
            O,
        );
        let p_len = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(v_mut),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: true,
            },
            REF_MUT_U32,
            O,
        );
        b.effect(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 61,
                        },
                        instantiation: 0,
                    },
                    link_name: s_process_loop,
                },
                args: vec![p_len],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        let v_shr2 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(v_mut),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_VEC,
            O,
        );
        let len2 = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Nop,
                args: vec![v_shr2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            U32,
            O,
        );
        let sum = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: len1,
                r: len2,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));
        (b.finish(), len1, len2, sum)
    };

    // Case 1: Defense 1 alone — even with an artificially empty summary for `process_loop`,
    // passing `&mut (*v).len` MUST invalidate `VecLen` so `len2` is NOT CSE'd to `len1`!
    let mut fe_empty = FieldEffects::default();
    fe_empty.closed_world = true;
    fe_empty.has_custom_allocator = false;
    fe_empty
        .fn_effects
        .insert("process_loop".to_owned().into(), FnEffectSummary::empty());
    {
        let (mut func, len1, len2, sum) = build_caller();
        func.verify(&interns.types).expect("pre-GVN verifies");
        let mut witnesses = Vec::new();
        run_with_field_effects(
            &mut func,
            &interns.types,
            Some(&interns),
            None,
            Some(&fe_empty),
            &mut witnesses,
        );
        func.verify(&interns.types).expect("post-GVN verifies");
        let sum_op = func.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .iter()
            .find(|op| op.result == Some(sum))
            .expect("sum exists");
        assert_eq!(
            sum_op.kind,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: len1,
                r: len2,
                ty: U32,
            },
            "GVN must NOT merge len2 into len1 across process_loop(&mut v.len) (Defense 1)"
        );
    }

    // Case 2: Defense 2 — `process_loop` summary is Unknown (as computed by `field_effects::analyze`
    // for unscoped `&mut usize` StoreThrough) and callee takes an opaque arg without `&mut v.len`.
    let mut fe_unk = FieldEffects::default();
    fe_unk.closed_world = true;
    fe_unk.has_custom_allocator = false;
    let mut eff_unk = FnEffectSummary::empty();
    eff_unk.vec_resize = VecResizeEffect::Unknown;
    fe_unk
        .fn_effects
        .insert("process_loop".to_owned().into(), eff_unk);
    {
        let (mut func, len1, len2, sum) = build_caller();
        let mut witnesses = Vec::new();
        run_with_field_effects(
            &mut func,
            &interns.types,
            Some(&interns),
            None,
            Some(&fe_unk),
            &mut witnesses,
        );
        func.verify(&interns.types).expect("post-GVN verifies");
        let sum_op = func.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .iter()
            .find(|op| op.result == Some(sum))
            .expect("sum exists");
        assert_eq!(
                sum_op.kind,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: len1,
                    r: len2,
                    ty: U32,
                },
            "GVN must NOT merge len2 into len1 when callee has VecResizeEffect::Unknown (Defense 2)"
        );
    }
}

struct VecSysSliceTestIds {
    vec_u32: TypeId,
    ref_vec: TypeId,
    ref_mut_vec: TypeId,
    ref_slice: TypeId,
    ref_mut_slice: TypeId,
    ref_sys: TypeId,
    ref_mut_sys: TypeId,
}

fn build_vec_sys_slice_test_interns() -> (Interns, VecSysSliceTestIds) {
    use crate::jir::types::{HeapAllocator, StructCandidate};

    let mut interns = Interns::new();
    for desc in make_table().iter() {
        interns.intern_type(desc.clone());
    }
    let align4 = std::num::NonZeroU64::new(4).unwrap();
    let ids = VecSysSliceTestIds {
        vec_u32: TypeId(70),
        ref_vec: TypeId(71),
        ref_mut_vec: TypeId(72),
        ref_slice: TypeId(74),
        ref_mut_slice: TypeId(75),
        ref_sys: TypeId(77),
        ref_mut_sys: TypeId(78),
    };
    const SLICE_U32: TypeId = TypeId(73);
    const SYS_TY: TypeId = TypeId(76);

    let s_vec = interns.intern_str("Vec");
    let s_len = interns.intern_str("len");
    let s_sys = interns.intern_str("System");
    let s_slots = interns.intern_str("slots");

    let mut vec_js = base_js(ids.vec_u32);
    vec_js.is_indirect = true;
    vec_js.needs_clone = true;
    interns.types.insert(TypeDescriptor {
        id: ids.vec_u32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 70,
            },
            args: vec![U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_len),
                    ty: U32,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, align4),
        js: vec_js,
    });
    for (id, mutable) in [(ids.ref_vec, false), (ids.ref_mut_vec, true)] {
        let mut js = base_js(id);
        js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee: ids.vec_u32,
                mutable,
            },
            layout: LayoutFacts::sized(4, align4),
            js,
        });
    }
    let mut slice_js = base_js(SLICE_U32);
    slice_js.is_indirect = true;
    interns.types.insert(TypeDescriptor {
        id: SLICE_U32,
        name: None,
        kind: TypeKind::Slice(U32),
        layout: LayoutFacts::unsized_layout(0, align4),
        js: slice_js,
    });
    for (id, mutable) in [(ids.ref_slice, false), (ids.ref_mut_slice, true)] {
        let mut js = base_js(id);
        js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_U32,
                mutable,
            },
            layout: LayoutFacts::sized(8, align4),
            js,
        });
    }
    let mut sys_js = base_js(SYS_TY);
    sys_js.is_indirect = true;
    interns.types.insert(TypeDescriptor {
        id: SYS_TY,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 76,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_sys,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_slots),
                    ty: ids.vec_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, align4),
        js: sys_js,
    });
    for (id, mutable) in [(ids.ref_sys, false), (ids.ref_mut_sys, true)] {
        let mut js = base_js(id);
        js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee: SYS_TY,
                mutable,
            },
            layout: LayoutFacts::sized(4, align4),
            js,
        });
    }
    (interns, ids)
}

fn count_slot_and_slice_ops(func: &Func, vec_ty: TypeId) -> (usize, usize, usize) {
    use crate::jir::semantic::StandardOperation;
    let mut slot_borrows = 0usize;
    let mut as_slice_calls = 0usize;
    let mut as_mut_slice_calls = 0usize;
    for blk in &func.blocks {
        for op in &blk.plain_ops {
            match &op.kind {
                OpKind::BorrowView { path, .. }
                    if path
                        .iter()
                        .any(|p| matches!(p, Proj::Field { field: 0, ty } if *ty == vec_ty)) =>
                {
                    slot_borrows += 1;
                }
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
                    ..
                } => as_slice_calls += 1,
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
                    ..
                } => as_mut_slice_calls += 1,
                _ => {}
            }
        }
    }
    (slot_borrows, as_slice_calls, as_mut_slice_calls)
}

#[test]
fn gvn_promotes_shared_to_mut_thin_borrow_and_vec_slice_across_mut_root() {
    use crate::jir::semantic::StandardOperation;

    let (interns, t) = build_vec_sys_slice_test_interns();

    // Positive 1: `&b.slots -> NativeVecAsSlice` followed by moved `&mut b.slots -> NativeVecAsMutSlice`.
    {
        let mut b = builder(vec![t.ref_mut_sys], U32);
        let entry = FuncBuilder::ENTRY;
        let sys = b.param(t.ref_mut_sys, O);
        let g = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(sys),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.vec_u32,
                    },
                ],
                mutable: false,
            },
            t.ref_vec,
            O,
        );
        let s1 = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Nop,
                args: vec![g],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            t.ref_slice,
            O,
        );
        let len1 = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s1,
                ty: t.ref_slice,
            },
            U32,
            O,
        );
        let l = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(sys),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.vec_u32,
                    },
                ],
                mutable: true,
            },
            t.ref_mut_vec,
            O,
        );
        let l_m = b.op(entry, OpKind::Move(l), t.ref_mut_vec, O);
        let s2 = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Nop,
                args: vec![l_m],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
            },
            t.ref_mut_slice,
            O,
        );
        let s2_m = b.op(entry, OpKind::Move(s2), t.ref_mut_slice, O);
        let len2 = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s2_m,
                ty: t.ref_mut_slice,
            },
            U32,
            O,
        );
        let sum = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: len1,
                r: len2,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre-GVN verifies");
        assert_eq!(count_slot_and_slice_ops(&func, t.vec_u32), (2, 1, 1));
        let mut witnesses = Vec::new();
        assert!(run_with_interns_and_effects(
            &mut func,
            &interns.types,
            Some(&interns),
            None,
            &mut witnesses,
        ));
        func.verify(&interns.types).expect("post-GVN verifies");
        assert_eq!(
            count_slot_and_slice_ops(&func, t.vec_u32),
            (1, 0, 1),
            "must hoist one `&mut b.slots` and one `NativeVecAsMutSlice`, eliminating both reloads"
        );
    }

    // Positive 2 (reverse direction, moved `&mut [u32]`): `&mut b.slots -> NativeVecAsMutSlice`
    // followed by `&b.slots -> NativeVecAsSlice` must share the single `NativeVecAsMutSlice`.
    {
        let mut b = builder(vec![t.ref_mut_sys], U32);
        let entry = FuncBuilder::ENTRY;
        let sys = b.param(t.ref_mut_sys, O);
        let l = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(sys),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.vec_u32,
                    },
                ],
                mutable: true,
            },
            t.ref_mut_vec,
            O,
        );
        let s1 = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Nop,
                args: vec![l],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
            },
            t.ref_mut_slice,
            O,
        );
        let s1_m = b.op(entry, OpKind::Move(s1), t.ref_mut_slice, O);
        let len1 = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s1_m,
                ty: t.ref_mut_slice,
            },
            U32,
            O,
        );
        let g = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(sys),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.vec_u32,
                    },
                ],
                mutable: false,
            },
            t.ref_vec,
            O,
        );
        let s2 = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Nop,
                args: vec![g],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            t.ref_slice,
            O,
        );
        let len2 = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s2,
                ty: t.ref_slice,
            },
            U32,
            O,
        );
        let sum = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: len1,
                r: len2,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre-GVN verifies");
        let mut witnesses = Vec::new();
        assert!(run_with_interns_and_effects(
            &mut func,
            &interns.types,
            Some(&interns),
            None,
            &mut witnesses,
        ));
        func.verify(&interns.types).expect("post-GVN verifies");
        assert_eq!(
            count_slot_and_slice_ops(&func, t.vec_u32),
            (1, 0, 1),
            "reverse direction must reuse the single NativeVecAsMutSlice via reborrow"
        );
    }
}

#[test]
fn gvn_vec_slice_promotion_fails_closed_on_immut_root_and_push() {
    use crate::jir::semantic::StandardOperation;

    let (interns, t) = build_vec_sys_slice_test_interns();

    // Negative 1: immutable `&System` root cannot synthesize `&mut b.slots`!
    {
        let mut b = builder(vec![t.ref_sys], U32);
        let entry = FuncBuilder::ENTRY;
        let sys = b.param(t.ref_sys, O);
        let g = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(sys),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.vec_u32,
                    },
                ],
                mutable: false,
            },
            t.ref_vec,
            O,
        );
        let s1 = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Nop,
                args: vec![g],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            t.ref_slice,
            O,
        );
        let len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s1,
                ty: t.ref_slice,
            },
            U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(len)));
        let func = b.finish();
        assert!(!super::memory::path_all_derefs_mutable(
            &func,
            &interns.types,
            super::key::PlaceRoot::Value(sys),
            &[
                super::key::ProjKey::Deref,
                super::key::ProjKey::Field {
                    field: 0,
                    ty: t.vec_u32,
                },
            ],
        ));
    }

    // Negative 2: intervening `NativeVecPush` invalidates `vec_slices` so the second slice MUST NOT
    // reuse the pre-push slice!
    {
        let mut b = builder(vec![t.ref_mut_sys, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let sys = b.param(t.ref_mut_sys, O);
        let elem = b.param(U32, O);
        let g = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(sys),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.vec_u32,
                    },
                ],
                mutable: false,
            },
            t.ref_vec,
            O,
        );
        let s1 = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Nop,
                args: vec![g],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            t.ref_slice,
            O,
        );
        let len1 = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s1,
                ty: t.ref_slice,
            },
            U32,
            O,
        );
        let v_push = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(sys),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.vec_u32,
                    },
                ],
                mutable: true,
            },
            t.ref_mut_vec,
            O,
        );
        b.effect(
            entry,
            OpKind::Call {
                callee: RCallee::Nop,
                args: vec![v_push, elem],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            O,
        );
        let l = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(sys),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.vec_u32,
                    },
                ],
                mutable: true,
            },
            t.ref_mut_vec,
            O,
        );
        let s2 = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Nop,
                args: vec![l],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
            },
            t.ref_mut_slice,
            O,
        );
        let len2 = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s2,
                ty: t.ref_mut_slice,
            },
            U32,
            O,
        );
        let sum = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: len1,
                r: len2,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre-GVN verifies");
        let mut witnesses = Vec::new();
        let _ = run_with_interns_and_effects(
            &mut func,
            &interns.types,
            Some(&interns),
            None,
            &mut witnesses,
        );
        func.verify(&interns.types).expect("post-GVN verifies");
        let (_, as_slice, as_mut_slice) = count_slot_and_slice_ops(&func, t.vec_u32);
        assert_eq!(
            (as_slice, as_mut_slice),
            (1, 1),
            "SOUNDNESS: intervening NativeVecPush must NOT share NativeVecAsSlice with NativeVecAsMutSlice"
        );
    }
}

#[derive(Clone, Copy)]
enum LocalCellLoopVariant {
    LocalCellOnly,
    AddrTakenCell,
    MutatingVecPush,
}

fn emit_vec_sys_len_load(
    b: &mut FuncBuilder,
    bb: RBlockId,
    sys: ValueId,
    t: &VecSysSliceTestIds,
) -> ValueId {
    use crate::jir::semantic::StandardOperation;
    let v_ref = b.op(
        bb,
        OpKind::BorrowView {
            root: Root::Value(sys),
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: t.vec_u32,
                },
            ],
            mutable: false,
        },
        t.ref_vec,
        O,
    );
    let slice = b.op(
        bb,
        OpKind::Call {
            callee: RCallee::Nop,
            args: vec![v_ref],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
        },
        t.ref_slice,
        O,
    );
    b.op(
        bb,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: slice,
            ty: t.ref_slice,
        },
        U32,
        O,
    )
}

fn run_local_cell_loop_gvn_case(
    interns: &Interns,
    t: &VecSysSliceTestIds,
    variant: LocalCellLoopVariant,
) -> (Func, usize, usize, usize, RBlockId, ValueId) {
    use crate::jir::semantic::StandardOperation;

    let mut b = builder(vec![t.ref_mut_sys, U32], U32);
    let entry = FuncBuilder::ENTRY;
    let loop1 = b.block();
    let after1 = b.block();
    let loop2 = b.block();
    let after2 = b.block();

    let sys = b.param(t.ref_mut_sys, O);
    let init_i = b.param(U32, O);
    let idx_cell = b.cell(U32, false, O);
    let one = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    b.effect(entry, OpKind::CellAlloc(idx_cell), O);
    b.effect(
        entry,
        OpKind::CellStore {
            cell: idx_cell,
            v: init_i,
        },
        O,
    );
    if matches!(variant, LocalCellLoopVariant::AddrTakenCell) {
        let _addr = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Cell(idx_cell),
                path: Vec::new(),
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
    }

    let len0 = emit_vec_sys_len_load(&mut b, entry, sys, t);
    let pre_cell_val = b.op(entry, OpKind::CellLoad(idx_cell), U32, O);
    b.effect(
        entry,
        OpKind::CellStore {
            cell: idx_cell,
            v: init_i,
        },
        O,
    );
    let len0_intra = emit_vec_sys_len_load(&mut b, entry, sys, t);
    let sum0 = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: len0,
            r: len0_intra,
            ty: U32,
        },
        U32,
        O,
    );
    b.terminate(entry, RTerm::Goto(BlockTarget::bare(loop1)));

    let c1 = b.op(loop1, OpKind::CellLoad(idx_cell), U32, O);
    let c1_next = b.op(
        loop1,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: c1,
            r: one,
            ty: U32,
        },
        U32,
        O,
    );
    b.effect(
        loop1,
        OpKind::CellStore {
            cell: idx_cell,
            v: c1_next,
        },
        O,
    );
    if matches!(variant, LocalCellLoopVariant::MutatingVecPush) {
        let v_mut = b.op(
            loop1,
            OpKind::BorrowView {
                root: Root::Value(sys),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.vec_u32,
                    },
                ],
                mutable: true,
            },
            t.ref_mut_vec,
            O,
        );
        b.effect(
            loop1,
            OpKind::Call {
                callee: RCallee::Nop,
                args: vec![v_mut, c1_next],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            O,
        );
    }
    b.terminate(
        loop1,
        RTerm::Switch {
            scrut: c1_next,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, after1)],
            default: BlockTarget::bare(loop1),
        },
    );

    let len1 = emit_vec_sys_len_load(&mut b, after1, sys, t);
    let post_cell_val = b.op(after1, OpKind::CellLoad(idx_cell), U32, O);
    let sum1 = b.op(
        after1,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: len1,
            r: post_cell_val,
            ty: U32,
        },
        U32,
        O,
    );
    b.terminate(after1, RTerm::Goto(BlockTarget::bare(loop2)));

    let c2 = b.op(loop2, OpKind::CellLoad(idx_cell), U32, O);
    let c2_next = b.op(
        loop2,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: c2,
            r: one,
            ty: U32,
        },
        U32,
        O,
    );
    b.effect(
        loop2,
        OpKind::CellStore {
            cell: idx_cell,
            v: c2_next,
        },
        O,
    );
    b.terminate(
        loop2,
        RTerm::Switch {
            scrut: c2_next,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, after2)],
            default: BlockTarget::bare(loop2),
        },
    );

    let len2 = emit_vec_sys_len_load(&mut b, after2, sys, t);
    let s01 = b.op(
        after2,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: sum0,
            r: sum1,
            ty: U32,
        },
        U32,
        O,
    );
    let s012 = b.op(
        after2,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: s01,
            r: len2,
            ty: U32,
        },
        U32,
        O,
    );
    let ret = b.op(
        after2,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: s012,
            r: pre_cell_val,
            ty: U32,
        },
        U32,
        O,
    );
    b.terminate(after2, RTerm::Return(Some(ret)));

    let mut func = b.finish();
    func.verify(&interns.types).expect("pre-GVN verifies");
    let mut witnesses = Vec::new();
    run_with_interns_and_effects(
        &mut func,
        &interns.types,
        Some(interns),
        None,
        &mut witnesses,
    );
    func.verify(&interns.types).expect("post-GVN verifies");

    let mut fresh_cache = crate::opt::copy_elide::FreshOwnedTypeCache::default();
    let mut dce_ws = dce::DceWorkspace::default();
    let mut dce_witnesses = Vec::new();
    dce::run_scoped_with_workspace_and_interns(
        &mut func,
        dce::DceRunEnv {
            table: &interns.types,
            interns: Some(interns),
            options: dce::Options::default(),
            scope: dce::DceScope::default(),
        },
        &mut fresh_cache,
        &mut dce_witnesses,
        &mut dce_ws,
    );
    func.verify(&interns.types).expect("post-DCE verifies");
    let (borrows, as_slice, _) = count_slot_and_slice_ops(&func, t.vec_u32);
    let ptr_metas = func
        .blocks
        .iter()
        .flat_map(|blk| blk.plain_ops.iter())
        .filter(|op| {
            matches!(
                op.kind,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    ..
                }
            )
        })
        .count();
    (func, borrows, as_slice, ptr_metas, after1, pre_cell_val)
}

#[test]
fn gvn_preserves_heap_and_vec_loads_across_local_cell_only_loops_and_fails_closed() {
    let (interns, t) = build_vec_sys_slice_test_interns();

    // 1. Positive: non-address-taken cell-only loops keep `&sys.slots`, `NativeVecAsSlice`, and
    //    `PtrMetadata` alive across intra-block `CellStore`, Loop 1, and Loop 2, while NEVER
    //    CSE'ing `CellLoad(idx_cell)` across `CellStore(idx_cell)`.
    let (pos_func, borrows, as_slice, ptr_metas, after1, pre_cell_val) =
        run_local_cell_loop_gvn_case(&interns, &t, LocalCellLoopVariant::LocalCellOnly);
    assert_eq!(
        (borrows, as_slice, ptr_metas),
        (1, 1, 1),
        "all 3 redundant &sys.slots / NativeVecAsSlice / PtrMetadata reloads must collapse to 1"
    );
    let after1_add = pos_func.blocks[after1]
        .plain_ops
        .iter()
        .find(|op| {
            matches!(
                op.kind,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    ..
                }
            )
        })
        .expect("after1 sum must remain");
    if let OpKind::Binary { l, r, .. } = after1_add.kind {
        assert_ne!(
            l, pre_cell_val,
            "post-loop CellLoad(idx_cell) must NOT CSE with pre-loop CellLoad"
        );
        assert_ne!(
            r, pre_cell_val,
            "post-loop CellLoad(idx_cell) must NOT CSE with pre-loop CellLoad"
        );
    }

    // 2. Negative 1: address-taken cell MUST fail closed at loop merges (`as_slice >= 3`).
    let (_, _, addr_taken_as_slice, _, _, _) =
        run_local_cell_loop_gvn_case(&interns, &t, LocalCellLoopVariant::AddrTakenCell);
    assert!(
        addr_taken_as_slice >= 3,
        "address-taken cell loop MUST invalidate NativeVecAsSlice at loop exits (got {addr_taken_as_slice})"
    );

    // 3. Negative 2: `NativeVecPush` inside Loop 1 MUST invalidate `NativeVecAsSlice` after Loop 1!
    let (_, _, push_as_slice, _, _, _) =
        run_local_cell_loop_gvn_case(&interns, &t, LocalCellLoopVariant::MutatingVecPush);
    assert!(
        push_as_slice >= 2,
        "NativeVecPush inside Loop 1 MUST invalidate NativeVecAsSlice at after1 (got {push_as_slice})"
    );
}

struct FreezeSharedTestIds {
    u32_ty: TypeId,
    bool_ty: TypeId,
    unsafe_cell_u32: TypeId,
    cell_u32: TypeId,
    ref_cell_u32: TypeId,
    freeze_struct: TypeId,
    elem_struct: TypeId,
    union_with_cell: TypeId,
    rc_elem: TypeId,
    ref_u32: TypeId,
    mut_ref_u32: TypeId,
    ref_cell_val: TypeId,
    ref_unsafe_cell: TypeId,
    ref_freeze: TypeId,
    mut_ref_freeze: TypeId,
    raw_const_freeze: TypeId,
    raw_const_u32: TypeId,
    ref_elem: TypeId,
    ref_union: TypeId,
    ref_rc_elem: TypeId,
    opaque_callee: RCallee,
}

fn intern_freeze_test_cells(interns: &mut Interns, ids: &FreezeSharedTestIds) {
    use crate::jir::types::{FieldIdx, StructCandidate, TransparentField};

    let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
    let f_value = interns.intern_str("value");
    let f_borrow = interns.intern_str("borrow");

    let mut uc_js = base_js(ids.u32_ty);
    uc_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: ids.u32_ty,
    });
    uc_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    let uc_full = interns.intern_str("core::cell::UnsafeCell<u32>");
    let uc_short = interns.intern_str("UnsafeCell");
    interns.intern_type(TypeDescriptor {
        id: ids.unsafe_cell_u32,
        name: Some(uc_full),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 301,
            },
            args: vec![ids.u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: uc_short,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_value),
                    ty: ids.u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: uc_js,
    });

    let mut cell_js = base_js(ids.u32_ty);
    cell_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: ids.unsafe_cell_u32,
    });
    cell_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    let cell_full = interns.intern_str("core::cell::Cell<u32>");
    let cell_short = interns.intern_str("Cell");
    interns.intern_type(TypeDescriptor {
        id: ids.cell_u32,
        name: Some(cell_full),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 302,
            },
            args: vec![ids.u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: cell_short,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_value),
                    ty: ids.unsafe_cell_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: cell_js,
    });

    let mut refcell_js = base_js(ids.ref_cell_u32);
    refcell_js.is_indirect = true;
    refcell_js.needs_clone = true;
    let refcell_meta = StructMeta {
        candidate: StructCandidate::RefCell,
        ..StructMeta::default()
    };
    let refcell_name = interns.intern_str("RefCell");
    interns.intern_type(TypeDescriptor {
        id: ids.ref_cell_u32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 303,
            },
            args: vec![ids.u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: refcell_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_borrow),
                        ty: ids.cell_u32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_value),
                        ty: ids.unsafe_cell_u32,
                        offset: 4,
                    },
                ]),
                meta: refcell_meta,
            },
        },
        layout: LayoutFacts::sized(8, align4),
        js: refcell_js,
    });
}

fn intern_freeze_test_structs(interns: &mut Interns, ids: &FreezeSharedTestIds) {
    use crate::jir::types::{HeapAllocator, StructCandidate};

    let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
    let align8 = std::num::NonZeroU64::new(8).expect("non-zero");
    let f_x = interns.intern_str("x");
    let f_y = interns.intern_str("y");
    let f_cache = interns.intern_str("cache");
    let f_cell = interns.intern_str("cell");
    let f_c = interns.intern_str("c");
    let f_ptr = interns.intern_str("ptr");

    let mut fs_js = base_js(ids.freeze_struct);
    fs_js.is_indirect = true;
    fs_js.needs_clone = true;
    fs_js.is_freeze = true;
    let fs_name = interns.intern_str("FreezeStruct");
    interns.intern_type(TypeDescriptor {
        id: ids.freeze_struct,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 304,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: fs_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_x),
                        ty: ids.u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_y),
                        ty: ids.u32_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, align4),
        js: fs_js,
    });

    let mut elem_js = base_js(ids.elem_struct);
    elem_js.is_indirect = true;
    elem_js.needs_clone = true;
    let elem_name = interns.intern_str("Element");
    interns.intern_type(TypeDescriptor {
        id: ids.elem_struct,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 305,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: elem_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_x),
                        ty: ids.u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_cache),
                        ty: ids.ref_cell_u32,
                        offset: 4,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_cell),
                        ty: ids.cell_u32,
                        offset: 12,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, align4),
        js: elem_js,
    });

    let mut union_js = base_js(ids.union_with_cell);
    union_js.is_indirect = true;
    union_js.needs_clone = true;
    let union_name = interns.intern_str("CellUnion");
    interns.intern_type(TypeDescriptor {
        id: ids.union_with_cell,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 306,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: union_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_x),
                        ty: ids.u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_c),
                        ty: ids.unsafe_cell_u32,
                        offset: 0,
                    },
                ]),
                opaque: false,
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: union_js,
    });

    let mut rc_js = base_js(ids.rc_elem);
    rc_js.is_indirect = true;
    rc_js.is_freeze = true;
    let rc_meta = StructMeta {
        candidate: StructCandidate::Rc(HeapAllocator::Global),
        ..StructMeta::default()
    };
    let rc_name = interns.intern_str("Rc");
    interns.intern_type(TypeDescriptor {
        id: ids.rc_elem,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 307,
            },
            args: vec![ids.elem_struct],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: rc_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_ptr),
                    ty: ids.ref_elem,
                    offset: 0,
                }]),
                meta: rc_meta,
            },
        },
        layout: LayoutFacts::sized(8, align8),
        js: rc_js,
    });
}

fn build_freeze_shared_test_interns() -> (Interns, FreezeSharedTestIds) {
    let mut interns = Interns::new();
    let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
    let align8 = std::num::NonZeroU64::new(8).expect("non-zero");

    let ids = FreezeSharedTestIds {
        u32_ty: TypeId(301),
        bool_ty: TypeId(302),
        unsafe_cell_u32: TypeId(303),
        cell_u32: TypeId(304),
        ref_cell_u32: TypeId(305),
        freeze_struct: TypeId(306),
        elem_struct: TypeId(307),
        union_with_cell: TypeId(308),
        rc_elem: TypeId(309),
        ref_u32: TypeId(310),
        mut_ref_u32: TypeId(311),
        ref_cell_val: TypeId(312),
        ref_unsafe_cell: TypeId(313),
        ref_freeze: TypeId(314),
        mut_ref_freeze: TypeId(315),
        raw_const_freeze: TypeId(316),
        raw_const_u32: TypeId(317),
        ref_elem: TypeId(318),
        ref_union: TypeId(319),
        ref_rc_elem: TypeId(320),
        opaque_callee: RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 901,
                },
                instantiation: 0,
            },
            link_name: interns.intern_str("opaque_side_effect"),
        },
    };

    let mut u32_js = base_js(ids.u32_ty);
    u32_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    u32_js.is_freeze = true;
    interns.intern_type(TypeDescriptor {
        id: ids.u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, align4),
        js: u32_js,
    });

    let mut bool_js = base_js(ids.bool_ty);
    bool_js.is_freeze = true;
    interns.intern_type(TypeDescriptor {
        id: ids.bool_ty,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: bool_js,
    });

    intern_freeze_test_cells(&mut interns, &ids);
    intern_freeze_test_structs(&mut interns, &ids);

    for (id, pointee, form, mutable) in [
        (ids.ref_u32, ids.u32_ty, PointerForm::Slot, false),
        (ids.mut_ref_u32, ids.u32_ty, PointerForm::Slot, true),
        (ids.ref_cell_val, ids.cell_u32, PointerForm::Slot, false),
        (
            ids.ref_unsafe_cell,
            ids.unsafe_cell_u32,
            PointerForm::Slot,
            false,
        ),
        (ids.ref_freeze, ids.freeze_struct, PointerForm::Thin, false),
        (
            ids.mut_ref_freeze,
            ids.freeze_struct,
            PointerForm::Thin,
            true,
        ),
        (ids.ref_elem, ids.elem_struct, PointerForm::Thin, false),
        (ids.ref_union, ids.union_with_cell, PointerForm::Thin, false),
        (ids.ref_rc_elem, ids.rc_elem, PointerForm::Thin, false),
    ] {
        let mut js = base_js(id);
        js.shape = JsShape::Pointer(form);
        js.is_freeze = true;
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(8, align8),
            js,
        });
    }
    for (id, pointee, form) in [
        (ids.raw_const_freeze, ids.freeze_struct, PointerForm::Thin),
        (ids.raw_const_u32, ids.u32_ty, PointerForm::Slot),
    ] {
        let mut js = base_js(id);
        js.shape = JsShape::Pointer(form);
        js.is_freeze = true;
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::RawPointer {
                pointee,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align8),
            js,
        });
    }
    (interns, ids)
}

fn emit_shared_field_load(
    b: &mut FuncBuilder,
    bb: RBlockId,
    root: Root,
    ptr_ty: TypeId,
    field: u32,
    field_ty: TypeId,
) -> ValueId {
    let mut path = Vec::with_capacity(2);
    if matches!(root, Root::Value(_)) {
        path.push(Proj::Deref);
    }
    path.push(Proj::Field {
        field,
        ty: field_ty,
    });
    let ptr = b.op(
        bb,
        OpKind::BorrowView {
            root,
            path,
            mutable: false,
        },
        ptr_ty,
        O,
    );
    b.op(bb, OpKind::Deref(ptr), field_ty, O)
}

#[test]
fn gvn_freeze_shared_ref_and_native_rc_deref_survive_opaque_call_and_store() {
    use crate::jir::semantic::StandardOperation;

    let (interns, t) = build_freeze_shared_test_interns();
    let entry = FuncBuilder::ENTRY;
    let mut w = Vec::new();

    // 1. `&FreezeStruct`: `r.x` CSEs across both an opaque call and an unrelated `&mut` store.
    let mut b = builder(vec![t.ref_freeze, t.mut_ref_u32], t.u32_ty);
    let r = b.param(t.ref_freeze, O);
    let out = b.param(t.mut_ref_u32, O);
    let x1 = emit_shared_field_load(&mut b, entry, Root::Value(r), t.ref_u32, 0, t.u32_ty);
    b.effect(
        entry,
        OpKind::Call {
            callee: t.opaque_callee,
            args: vec![r],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        O,
    );
    let c42 = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 42,
            width: IntWidth::W32,
        }),
        t.u32_ty,
        O,
    );
    b.effect(entry, OpKind::StoreThrough { ptr: out, v: c42 }, O);
    let x2 = emit_shared_field_load(&mut b, entry, Root::Value(r), t.ref_u32, 0, t.u32_ty);
    let sum = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x1,
            r: x2,
            ty: t.u32_ty,
        },
        t.u32_ty,
        O,
    );
    b.terminate(entry, RTerm::Return(Some(sum)));
    let mut func = b.finish();
    func.verify(&interns.types).expect("pre-GVN verifies");
    assert!(run_with_interns_and_effects(
        &mut func,
        &interns.types,
        Some(&interns),
        None,
        &mut w,
    ));
    func.verify(&interns.types).expect("post-GVN verifies");
    let add_op = func.blocks[entry]
        .plain_ops
        .iter()
        .find(|op| op.result == Some(sum))
        .expect("sum op");
    assert_eq!(
        add_op.kind,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x1,
            r: x1,
            ty: t.u32_ty,
        },
        "&FreezeStruct field load must CSE across opaque call and unrelated &mut store"
    );

    // 2. `&Element` (`!Freeze` struct with sibling `RefCell`/`Cell`): `r.x` (`Freeze` field!)
    //    CSEs across an opaque call AND a diamond merge block.
    let mut b = builder(vec![t.ref_elem, t.bool_ty], t.u32_ty);
    let r = b.param(t.ref_elem, O);
    let cond = b.param(t.bool_ty, O);
    let then_bb = b.block();
    let merge_bb = b.block();
    let x1 = emit_shared_field_load(&mut b, entry, Root::Value(r), t.ref_u32, 0, t.u32_ty);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: t.bool_ty,
            cases: vec![SwitchCase::bare(1, then_bb)],
            default: BlockTarget::bare(merge_bb),
        },
    );
    b.effect(
        then_bb,
        OpKind::Call {
            callee: t.opaque_callee,
            args: vec![r],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        O,
    );
    b.terminate(then_bb, RTerm::Goto(BlockTarget::bare(merge_bb)));
    let x2 = emit_shared_field_load(&mut b, merge_bb, Root::Value(r), t.ref_u32, 0, t.u32_ty);
    let sum = b.op(
        merge_bb,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x1,
            r: x2,
            ty: t.u32_ty,
        },
        t.u32_ty,
        O,
    );
    b.terminate(merge_bb, RTerm::Return(Some(sum)));
    let mut func = b.finish();
    func.verify(&interns.types).expect("pre-GVN verifies");
    assert!(run_with_interns_and_effects(
        &mut func,
        &interns.types,
        Some(&interns),
        None,
        &mut w,
    ));
    func.verify(&interns.types).expect("post-GVN verifies");
    let add_op = func.blocks[merge_bb]
        .plain_ops
        .iter()
        .find(|op| op.result == Some(sum))
        .expect("merge sum op");
    assert_eq!(
        add_op.kind,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x1,
            r: x1,
            ty: t.u32_ty,
        },
        "Freeze field of !Freeze struct with sibling RefCell must CSE across call + merge"
    );

    // 3. `NativeRcDeref(&rc)` CSEs across opaque call, enabling downstream `e.x` CSE as well.
    let mut b = builder(vec![t.ref_rc_elem], t.u32_ty);
    let rc = b.param(t.ref_rc_elem, O);
    let e1 = b.op(
        entry,
        OpKind::Call {
            callee: RCallee::Nop,
            args: vec![rc],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
        },
        t.ref_elem,
        O,
    );
    let x1 = emit_shared_field_load(&mut b, entry, Root::Value(e1), t.ref_u32, 0, t.u32_ty);
    b.effect(
        entry,
        OpKind::Call {
            callee: t.opaque_callee,
            args: vec![e1],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        O,
    );
    let e2 = b.op(
        entry,
        OpKind::Call {
            callee: RCallee::Nop,
            args: vec![rc],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
        },
        t.ref_elem,
        O,
    );
    let x2 = emit_shared_field_load(&mut b, entry, Root::Value(e2), t.ref_u32, 0, t.u32_ty);
    let sum = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x1,
            r: x2,
            ty: t.u32_ty,
        },
        t.u32_ty,
        O,
    );
    b.terminate(entry, RTerm::Return(Some(sum)));
    let mut func = b.finish();
    func.verify(&interns.types).expect("pre-GVN verifies");
    assert!(run_with_interns_and_effects(
        &mut func,
        &interns.types,
        Some(&interns),
        None,
        &mut w,
    ));
    func.verify(&interns.types).expect("post-GVN verifies");
    let add_op = func.blocks[entry]
        .plain_ops
        .iter()
        .find(|op| op.result == Some(sum))
        .expect("rc sum op");
    assert_eq!(
        add_op.kind,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x1,
            r: x1,
            ty: t.u32_ty,
        },
        "NativeRcDeref(&rc) and downstream Freeze field load must CSE across opaque call"
    );
}

#[test]
fn gvn_freeze_shared_ref_fails_closed_on_interior_mut_mut_ref_raw_union_and_local_cell() {
    let (interns, t) = build_freeze_shared_test_interns();
    let entry = FuncBuilder::ENTRY;
    let mut w = Vec::new();

    let mut assert_not_cse = |mut func: Func, second_deref: ValueId, msg: &str| {
        func.verify(&interns.types).expect("pre-GVN verifies");
        assert!(
            !run_with_interns_and_effects(&mut func, &interns.types, Some(&interns), None, &mut w,),
            "{msg}: GVN must not transform function"
        );
        func.verify(&interns.types).expect("post-GVN verifies");
        let op = func.blocks[entry]
            .plain_ops
            .iter()
            .find(|op| op.result == Some(second_deref))
            .expect("second deref op exists");
        assert!(
            matches!(op.kind, OpKind::Deref(_)),
            "{msg} (rewritten to {:?})",
            op.kind
        );
    };

    // 1-4: shared-borrow negative controls (Cell field, UnsafeCell, &mut, Union).
    for (param_ty, ptr_ty, field, field_ty, msg) in [
        (
            t.ref_elem,
            t.ref_cell_val,
            2u32,
            t.cell_u32,
            "!Freeze Cell<u32> field on &Element must NOT CSE across opaque call",
        ),
        (
            t.ref_unsafe_cell,
            t.ref_u32,
            0u32,
            t.u32_ty,
            "field inside UnsafeCell<u32> must NOT CSE across opaque call",
        ),
        (
            t.mut_ref_freeze,
            t.ref_u32,
            0u32,
            t.u32_ty,
            "&mut FreezeStruct field load must NOT CSE across opaque call",
        ),
        (
            t.ref_union,
            t.ref_u32,
            0u32,
            t.u32_ty,
            "&CellUnion field load must NOT CSE across opaque call",
        ),
    ] {
        let mut b = builder(vec![param_ty], field_ty);
        let p = b.param(param_ty, O);
        let v1 = emit_shared_field_load(&mut b, entry, Root::Value(p), ptr_ty, field, field_ty);
        b.effect(
            entry,
            OpKind::Call {
                callee: t.opaque_callee,
                args: vec![p, v1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        let v2 = emit_shared_field_load(&mut b, entry, Root::Value(p), ptr_ty, field, field_ty);
        b.terminate(entry, RTerm::Return(Some(v2)));
        assert_not_cse(b.finish(), v2, msg);
    }

    // 5. `*const FreezeStruct` raw pointer MUST fail closed.
    let mut b = builder(vec![t.raw_const_freeze], t.u32_ty);
    let raw = b.param(t.raw_const_freeze, O);
    let raw_p1 = b.op(
        entry,
        OpKind::RawView {
            root: Root::Value(raw),
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: t.u32_ty,
                },
            ],
            mutable: false,
        },
        t.raw_const_u32,
        O,
    );
    let v1 = b.op(entry, OpKind::Deref(raw_p1), t.u32_ty, O);
    b.effect(
        entry,
        OpKind::Call {
            callee: t.opaque_callee,
            args: vec![raw, v1],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        O,
    );
    let raw_p2 = b.op(
        entry,
        OpKind::RawView {
            root: Root::Value(raw),
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: t.u32_ty,
                },
            ],
            mutable: false,
        },
        t.raw_const_u32,
        O,
    );
    let v2 = b.op(entry, OpKind::Deref(raw_p2), t.u32_ty, O);
    b.terminate(entry, RTerm::Return(Some(v2)));
    assert_not_cse(
        b.finish(),
        v2,
        "*const FreezeStruct raw-pointer load must NOT CSE across opaque call",
    );

    // 6. Local `Cell` mutated via `&mut` after first shared borrow ends MUST fail closed.
    let mut b = builder(vec![t.freeze_struct], t.u32_ty);
    let init = b.param(t.freeze_struct, O);
    let cell = b.cell(t.freeze_struct, false, O);
    b.effect(entry, OpKind::CellAlloc(cell), O);
    b.effect(entry, OpKind::CellStore { cell, v: init }, O);
    let v1 = emit_shared_field_load(&mut b, entry, Root::Cell(cell), t.ref_u32, 0, t.u32_ty);
    let mut_c = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Cell(cell),
            path: Vec::new(),
            mutable: true,
        },
        t.mut_ref_freeze,
        O,
    );
    b.effect(
        entry,
        OpKind::Call {
            callee: t.opaque_callee,
            args: vec![mut_c],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        O,
    );
    let v2 = emit_shared_field_load(&mut b, entry, Root::Cell(cell), t.ref_u32, 0, t.u32_ty);
    let sum = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: v1,
            r: v2,
            ty: t.u32_ty,
        },
        t.u32_ty,
        O,
    );
    b.terminate(entry, RTerm::Return(Some(sum)));
    assert_not_cse(
        b.finish(),
        v2,
        "local Cell field mutated after shared borrow ends must NOT CSE",
    );
}

const GVN_CLOSURE_TUP: TypeId = TypeId(401);
const GVN_MUT_REF_SLICE_U32: TypeId = TypeId(402);
const GVN_MUT_REF_U32_LOC: TypeId = TypeId(403);
const GVN_F64_TY: TypeId = TypeId(404);

fn make_gvn_closure_and_math_interns() -> (Interns, StrId, StrId, StrId) {
    let mut interns = Interns::new();
    for desc in make_table().iter() {
        interns.intern_type(desc.clone());
    }
    let align4 = std::num::NonZeroU64::new(4).unwrap();
    let align8 = std::num::NonZeroU64::new(8).unwrap();

    let mut tup_js = base_js(GVN_CLOSURE_TUP);
    tup_js.is_indirect = true;
    interns.intern_type(TypeDescriptor {
        id: GVN_CLOSURE_TUP,
        name: None,
        kind: TypeKind::Tuple(vec![U32, REF_SLICE_U32]),
        layout: LayoutFacts::sized(12, align4),
        js: tup_js,
    });
    let mut mut_slice_js = base_js(GVN_MUT_REF_SLICE_U32);
    mut_slice_js.shape = JsShape::Pointer(PointerForm::FatSlice);
    interns.intern_type(TypeDescriptor {
        id: GVN_MUT_REF_SLICE_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: SLICE_U32,
            mutable: true,
        },
        layout: LayoutFacts::sized(8, align4),
        js: mut_slice_js,
    });
    let mut mut_u32_js = base_js(GVN_MUT_REF_U32_LOC);
    mut_u32_js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.intern_type(TypeDescriptor {
        id: GVN_MUT_REF_U32_LOC,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, align4),
        js: mut_u32_js,
    });
    let f64_js = base_js(GVN_F64_TY);
    interns.intern_type(TypeDescriptor {
        id: GVN_F64_TY,
        name: None,
        kind: TypeKind::Float(crate::jir::types::FloatWidth::F64),
        layout: LayoutFacts::sized(8, align8),
        js: f64_js,
    });
    let sin_sym = interns.intern_str("sinf64");
    let cos_sym = interns.intern_str("cosf64");
    let get_unchecked_sym = interns.intern_str("slice_get_unchecked");
    (interns, sin_sym, cos_sym, get_unchecked_sym)
}

#[test]
fn gvn_dedups_dominated_bounds_check_and_immutable_slice_loads_across_closures() {
    let (interns, _, _, _) = make_gvn_closure_and_math_interns();
    let table = &interns.types;

    // Two closure aggregates sharing immutable `s: &[u32]`, swapped `Lt`/`Gt` bounds checks
    // across dominating blocks, plus duplicate `Deref(BorrowView([Deref, Index(c)]))`.
    let mut b = builder(vec![REF_SLICE_U32, U32, U32, U32, BOOL], U32);
    let entry = FuncBuilder::ENTRY;
    let then_bb = b.block();
    let else_bb = b.block();
    let s = b.param(REF_SLICE_U32, O);
    let c = b.param(U32, O);
    let lim1 = b.param(U32, O);
    let lim2 = b.param(U32, O);
    let flag = b.param(BOOL, O);

    let q = b.op(
        entry,
        OpKind::Aggregate {
            ty: GVN_CLOSURE_TUP,
            variant: 0,
            active_field: None,
            fields: vec![lim1, s],
        },
        GVN_CLOSURE_TUP,
        O,
    );
    let u = b.op(
        entry,
        OpKind::Aggregate {
            ty: GVN_CLOSURE_TUP,
            variant: 0,
            active_field: None,
            fields: vec![lim2, s],
        },
        GVN_CLOSURE_TUP,
        O,
    );
    let t = b.op(
        entry,
        OpKind::Field {
            base: q,
            variant: None,
            field: 1,
        },
        REF_SLICE_U32,
        O,
    );
    let len1 = b.op(
        entry,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: t,
            ty: REF_SLICE_U32,
        },
        U32,
        O,
    );
    let cmp1 = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: c,
            r: len1,
            ty: U32,
        },
        BOOL,
        O,
    );
    b.effect(
        entry,
        OpKind::Assert {
            cond: cmp1,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: len1,
                index: c,
            },
            track_caller: CallerLocation::NotTracked,
        },
        O,
    );
    let p1 = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(t),
            path: vec![Proj::Deref, Proj::Index(c)],
            mutable: false,
        },
        REF_U32,
        O,
    );
    let h = b.op(entry, OpKind::Deref(p1), U32, O);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: flag,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, else_bb)],
            default: BlockTarget::bare(then_bb),
        },
    );

    let v = b.op(
        then_bb,
        OpKind::Field {
            base: u,
            variant: None,
            field: 1,
        },
        REF_SLICE_U32,
        O,
    );
    let len2 = b.op(
        then_bb,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v,
            ty: REF_SLICE_U32,
        },
        U32,
        O,
    );
    let cmp2 = b.op(
        then_bb,
        OpKind::Binary {
            op: BinaryOp::Gt,
            l: len2,
            r: c,
            ty: U32,
        },
        BOOL,
        O,
    );
    b.effect(
        then_bb,
        OpKind::Assert {
            cond: cmp2,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: len2,
                index: c,
            },
            track_caller: CallerLocation::NotTracked,
        },
        O,
    );
    let p2 = b.op(
        then_bb,
        OpKind::BorrowView {
            root: Root::Value(v),
            path: vec![Proj::Deref, Proj::Index(c)],
            mutable: false,
        },
        REF_U32,
        O,
    );
    let l = b.op(then_bb, OpKind::Deref(p2), U32, O);
    let sum = b.op(
        then_bb,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: h,
            r: l,
            ty: U32,
        },
        U32,
        O,
    );
    b.terminate(then_bb, RTerm::Return(Some(sum)));
    b.terminate(else_bb, RTerm::Return(Some(h)));

    let mut func = b.finish();
    func.verify(table).expect("pre-GVN verifies");
    let mut w = Vec::new();
    assert!(run_with_interns_and_effects(
        &mut func,
        table,
        Some(&interns),
        None,
        &mut w
    ));
    func.verify(table).expect("post-GVN verifies");
    assert_eq!(
        func.blocks[then_bb]
            .plain_ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::Assert { .. }))
            .count(),
        0,
        "duplicate dominated BoundsCheck with swapped `len > c` must be eliminated"
    );
    let sum_op = func.blocks[then_bb]
        .plain_ops
        .iter()
        .find(|op| op.result == Some(sum))
        .expect("sum op");
    assert_eq!(
        sum_op.kind,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: h,
            r: h,
            ty: U32,
        },
        "second immutable slice element load must CSE to first load `h`"
    );
}

#[test]
fn gvn_slice_get_unchecked_and_non_dominating_asserts_fail_closed() {
    let (interns, _, _, get_unchecked_sym) = make_gvn_closure_and_math_interns();
    let table = &interns.types;

    // 1. Positive: `Deref(Intrinsic("slice_get_unchecked", [s, c]))` CSEs for shared `&[u32]`.
    {
        let mut b = builder(vec![REF_SLICE_U32, U32], U32);
        let e = FuncBuilder::ENTRY;
        let s = b.param(REF_SLICE_U32, O);
        let c = b.param(U32, O);
        let ptr1 = b.op(
            e,
            OpKind::Intrinsic {
                name: get_unchecked_sym,
                args: vec![s, c],
                types: Vec::new(),
                fallback: None,
                track_caller: CallerLocation::None,
            },
            REF_U32,
            O,
        );
        let v1 = b.op(e, OpKind::Deref(ptr1), U32, O);
        let ptr2 = b.op(
            e,
            OpKind::Intrinsic {
                name: get_unchecked_sym,
                args: vec![s, c],
                types: Vec::new(),
                fallback: None,
                track_caller: CallerLocation::None,
            },
            REF_U32,
            O,
        );
        let v2 = b.op(e, OpKind::Deref(ptr2), U32, O);
        let sum = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: v1,
                r: v2,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(sum)));
        let mut func = b.finish();
        let mut w = Vec::new();
        assert!(run_with_interns_and_effects(
            &mut func,
            table,
            Some(&interns),
            None,
            &mut w
        ));
        func.verify(table).expect("post-GVN verifies");
        let sum_op = func.blocks[e]
            .plain_ops
            .iter()
            .find(|op| op.result == Some(sum))
            .expect("sum");
        assert_eq!(
            sum_op.kind,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: v1,
                r: v1,
                ty: U32,
            }
        );
    }

    // 2. Fail closed: `&mut [u32]` with intervening `StoreThrough` must NOT CSE second load.
    {
        let mut bm = builder(vec![GVN_MUT_REF_SLICE_U32, U32, U32], U32);
        let em = FuncBuilder::ENTRY;
        let sm = bm.param(GVN_MUT_REF_SLICE_U32, O);
        let cm = bm.param(U32, O);
        let val = bm.param(U32, O);
        let mp1 = bm.op(
            em,
            OpKind::BorrowView {
                root: Root::Value(sm),
                path: vec![Proj::Deref, Proj::Index(cm)],
                mutable: true,
            },
            GVN_MUT_REF_U32_LOC,
            O,
        );
        let mv1 = bm.op(em, OpKind::Deref(mp1), U32, O);
        let mp_w = bm.op(
            em,
            OpKind::BorrowView {
                root: Root::Value(sm),
                path: vec![Proj::Deref, Proj::Index(val)],
                mutable: true,
            },
            GVN_MUT_REF_U32_LOC,
            O,
        );
        bm.effect(em, OpKind::StoreThrough { ptr: mp_w, v: val }, O);
        let mp2 = bm.op(
            em,
            OpKind::BorrowView {
                root: Root::Value(sm),
                path: vec![Proj::Deref, Proj::Index(cm)],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let mv2 = bm.op(em, OpKind::Deref(mp2), U32, O);
        let msum = bm.op(
            em,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: mv1,
                r: mv2,
                ty: U32,
            },
            U32,
            O,
        );
        bm.terminate(em, RTerm::Return(Some(msum)));
        let mut mfunc = bm.finish();
        let mut w = Vec::new();
        let _ = run_with_interns_and_effects(&mut mfunc, table, Some(&interns), None, &mut w);
        mfunc.verify(table).expect("post-GVN mut verifies");
        let msum_op = mfunc.blocks[em]
            .plain_ops
            .iter()
            .find(|op| op.result == Some(msum))
            .expect("msum");
        assert_eq!(
            msum_op.kind,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: mv1,
                r: mv2,
                ty: U32,
            },
            "intervening dynamic StoreThrough on &mut [u32] must prevent CSE of slice element load"
        );
    }

    // 3. Fail closed: sibling non-dominating blocks with identical `Assert` keep both asserts.
    {
        let mut b = builder(vec![U32, U32, BOOL], U32);
        let e = FuncBuilder::ENTRY;
        let b1 = b.block();
        let b2 = b.block();
        let idx = b.param(U32, O);
        let len = b.param(U32, O);
        let flag = b.param(BOOL, O);
        let cmp = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: idx,
                r: len,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            e,
            RTerm::Switch {
                scrut: flag,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, b2)],
                default: BlockTarget::bare(b1),
            },
        );
        for arm in [b1, b2] {
            b.effect(
                arm,
                OpKind::Assert {
                    cond: cmp,
                    expected: true,
                    msg: RAssertMessage::BoundsCheck {
                        length: len,
                        index: idx,
                    },
                    track_caller: CallerLocation::NotTracked,
                },
                O,
            );
            b.terminate(arm, RTerm::Return(Some(idx)));
        }
        let mut func = b.finish();
        let mut w = Vec::new();
        let _ = run_with_interns_and_effects(&mut func, table, Some(&interns), None, &mut w);
        assert_eq!(
            func.blocks[b1]
                .plain_ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::Assert { .. }))
                .count(),
            1
        );
        assert_eq!(
            func.blocks[b2]
                .plain_ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::Assert { .. }))
                .count(),
            1,
            "sibling non-dominating Assert must NOT be eliminated"
        );
    }
}

#[test]
fn gvn_cses_pure_sinf64_cosf64_across_dominating_blocks() {
    let (interns, sin_sym, cos_sym, _) = make_gvn_closure_and_math_interns();
    let table = &interns.types;

    let mut b = builder(vec![GVN_F64_TY, GVN_F64_TY, BOOL], GVN_F64_TY);
    let e = FuncBuilder::ENTRY;
    let then_bb = b.block();
    let else_bb = b.block();
    let x = b.param(GVN_F64_TY, O);
    let y = b.param(GVN_F64_TY, O);
    let flag = b.param(BOOL, O);
    let s1 = b.op(
        e,
        OpKind::Intrinsic {
            name: sin_sym,
            args: vec![x],
            types: Vec::new(),
            fallback: None,
            track_caller: CallerLocation::None,
        },
        GVN_F64_TY,
        O,
    );
    let c1 = b.op(
        e,
        OpKind::Intrinsic {
            name: cos_sym,
            args: vec![x],
            types: Vec::new(),
            fallback: None,
            track_caller: CallerLocation::None,
        },
        GVN_F64_TY,
        O,
    );
    b.terminate(
        e,
        RTerm::Switch {
            scrut: flag,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, else_bb)],
            default: BlockTarget::bare(then_bb),
        },
    );
    let s2 = b.op(
        then_bb,
        OpKind::Intrinsic {
            name: sin_sym,
            args: vec![x],
            types: Vec::new(),
            fallback: None,
            track_caller: CallerLocation::None,
        },
        GVN_F64_TY,
        O,
    );
    let c2 = b.op(
        then_bb,
        OpKind::Intrinsic {
            name: cos_sym,
            args: vec![x],
            types: Vec::new(),
            fallback: None,
            track_caller: CallerLocation::None,
        },
        GVN_F64_TY,
        O,
    );
    let sy = b.op(
        then_bb,
        OpKind::Intrinsic {
            name: sin_sym,
            args: vec![y],
            types: Vec::new(),
            fallback: None,
            track_caller: CallerLocation::None,
        },
        GVN_F64_TY,
        O,
    );
    let t1 = b.op(
        then_bb,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: s2,
            r: c2,
            ty: GVN_F64_TY,
        },
        GVN_F64_TY,
        O,
    );
    let t2 = b.op(
        then_bb,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: t1,
            r: sy,
            ty: GVN_F64_TY,
        },
        GVN_F64_TY,
        O,
    );
    b.terminate(then_bb, RTerm::Return(Some(t2)));
    b.terminate(else_bb, RTerm::Return(Some(s1)));

    let mut func = b.finish();
    func.verify(table).expect("pre-GVN sin/cos verifies");
    let mut w = Vec::new();
    assert!(run_with_interns_and_effects(
        &mut func,
        table,
        Some(&interns),
        None,
        &mut w
    ));
    func.verify(table).expect("post-GVN sin/cos verifies");
    let add1 = func.blocks[then_bb]
        .plain_ops
        .iter()
        .find(|op| op.result == Some(t1))
        .expect("t1");
    assert_eq!(
        add1.kind,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: s1,
            r: c1,
            ty: GVN_F64_TY,
        },
        "dominated duplicate sinf64(x) and cosf64(x) must CSE to s1 and c1"
    );
    let add2 = func.blocks[then_bb]
        .plain_ops
        .iter()
        .find(|op| op.result == Some(t2))
        .expect("t2");
    assert_eq!(
        add2.kind,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: t1,
            r: sy,
            ty: GVN_F64_TY,
        },
        "sinf64(y) on distinct operand must NOT CSE with sinf64(x)"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests clean load diamonds, clobbered fail-closed diamonds, and flipped pure arithmetic diamonds"
)]
fn gvn_diamond_cfg_cse_deduplicates_pure_and_load_diamonds_and_fails_closed_on_writes() {
    use crate::jir::repr::{BlockTarget, Proj, Root, SwitchCase};
    use crate::jir::InlineHint;

    let (interns, _ids) = build_freeze_shared_test_interns();
    let table = &interns.types;
    let u32_ty = _ids.u32_ty;
    let bool_ty = _ids.bool_ty;
    let ref_u32 = _ids.ref_u32;
    let mut_ref_u32 = _ids.mut_ref_u32;

    // 1. Positive A + Negative A: triple `if (o === 0) { *p0 } else { *p1 }` load diamonds.
    //    Without an intervening write, diamonds 2 & 3 CSE to diamond 1's merge phi `y1`.
    //    With an intervening `StoreThrough`, diamond 2 MUST NOT CSE with diamond 1.
    let run_load_diamonds =
        |insert_store_between: bool| -> (Func, ValueId, ValueId, ValueId, RBlockId) {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 9801 + u64::from(insert_store_between),
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 4,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                    arguments: vec![u32_ty, ref_u32, ref_u32, mut_ref_u32],
                    result: u32_ty,
                },
            );
            let o = b.param(u32_ty, O);
            let p0 = b.param(ref_u32, O);
            let p1 = b.param(ref_u32, O);
            let mp = b.param(mut_ref_u32, O);

            let a1 = b.block();
            let b1 = b.block();
            let join1 = b.block();
            let y1 = b.block_param(join1, u32_ty, O);
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: o,
                    scrut_ty: u32_ty,
                    cases: vec![SwitchCase::bare(0, a1)],
                    default: BlockTarget::bare(b1),
                },
            );
            let d1a = b.op(a1, OpKind::Deref(p0), u32_ty, O);
            b.terminate(a1, RTerm::Goto(BlockTarget::new(join1, vec![d1a])));
            let d1b = b.op(b1, OpKind::Deref(p1), u32_ty, O);
            b.terminate(b1, RTerm::Goto(BlockTarget::new(join1, vec![d1b])));

            if insert_store_between {
                let c9 = b.op(
                    join1,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 9,
                        width: IntWidth::W32,
                    }),
                    u32_ty,
                    O,
                );
                b.effect(join1, OpKind::StoreThrough { ptr: mp, v: c9 }, O);
            }

            let a2 = b.block();
            let b2 = b.block();
            let join2 = b.block();
            let y2 = b.block_param(join2, u32_ty, O);
            b.terminate(
                join1,
                RTerm::Switch {
                    scrut: o,
                    scrut_ty: u32_ty,
                    cases: vec![SwitchCase::bare(0, a2)],
                    default: BlockTarget::bare(b2),
                },
            );
            let d2a = b.op(a2, OpKind::Deref(p0), u32_ty, O);
            b.terminate(a2, RTerm::Goto(BlockTarget::new(join2, vec![d2a])));
            let d2b = b.op(b2, OpKind::Deref(p1), u32_ty, O);
            b.terminate(b2, RTerm::Goto(BlockTarget::new(join2, vec![d2b])));

            let a3 = b.block();
            let b3 = b.block();
            let join3 = b.block();
            let y3 = b.block_param(join3, u32_ty, O);
            b.terminate(
                join2,
                RTerm::Switch {
                    scrut: o,
                    scrut_ty: u32_ty,
                    cases: vec![SwitchCase::bare(0, a3)],
                    default: BlockTarget::bare(b3),
                },
            );
            let d3a = b.op(a3, OpKind::Deref(p0), u32_ty, O);
            b.terminate(a3, RTerm::Goto(BlockTarget::new(join3, vec![d3a])));
            let d3b = b.op(b3, OpKind::Deref(p1), u32_ty, O);
            b.terminate(b3, RTerm::Goto(BlockTarget::new(join3, vec![d3b])));

            let s12 = b.op(
                join3,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: y1,
                    r: y2,
                    ty: u32_ty,
                },
                u32_ty,
                O,
            );
            let s123 = b.op(
                join3,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: s12,
                    r: y3,
                    ty: u32_ty,
                },
                u32_ty,
                O,
            );
            b.terminate(join3, RTerm::Return(Some(s123)));

            let mut func = b.finish();
            func.verify(table).expect("pre-GVN verifies");
            let mut w = Vec::new();
            run_with_interns_and_effects(&mut func, table, Some(&interns), None, &mut w);
            func.verify(table).expect("post-GVN verifies");
            (func, y1, y2, y3, join3)
        };

    let (clean_func, y1, y2, y3, join3) = run_load_diamonds(false);
    let clean_adds: Vec<(ValueId, ValueId)> = clean_func.blocks[join3]
        .plain_ops
        .iter()
        .filter_map(|op| match op.kind {
            OpKind::Binary {
                op: BinaryOp::Add,
                l,
                r,
                ..
            } => Some((l, r)),
            _ => None,
        })
        .collect();
    assert_eq!(clean_adds.len(), 2);
    assert_eq!(
        clean_adds[0],
        (y1, y1),
        "second clean diamond phi y2 must CSE to first diamond phi y1"
    );
    assert_eq!(
        clean_adds[1].1, y1,
        "third clean diamond phi y3 must CSE to first diamond phi y1"
    );
    let _ = (y2, y3);

    let (clobbered_func, cy1, cy2, _cy3, cjoin3) = run_load_diamonds(true);
    let clobbered_adds: Vec<(ValueId, ValueId)> = clobbered_func.blocks[cjoin3]
        .plain_ops
        .iter()
        .filter_map(|op| match op.kind {
            OpKind::Binary {
                op: BinaryOp::Add,
                l,
                r,
                ..
            } => Some((l, r)),
            _ => None,
        })
        .collect();
    assert_eq!(
        clobbered_adds[0],
        (cy1, cy2),
        "intervening StoreThrough MUST prevent memory-reading diamond 2 from CSE'ing with diamond 1"
    );
    assert_eq!(
        clobbered_adds[1].1, cy2,
        "diamond 3 after the store still CSEs with post-store diamond 2"
    );

    // 2. Positive B: pure arithmetic diamond survives StoreThrough and matches flipped `!b` switch.
    let mut pb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 9803,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 3,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![bool_ty, u32_ty, mut_ref_u32],
            result: u32_ty,
        },
    );
    let cond = pb.param(bool_ty, O);
    let x = pb.param(u32_ty, O);
    let mp = pb.param(mut_ref_u32, O);
    let t1 = pb.block();
    let e1 = pb.block();
    let j1 = pb.block();
    let p_v1 = pb.block_param(j1, u32_ty, O);
    pb.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: bool_ty,
            cases: vec![SwitchCase::bare(1, t1)],
            default: BlockTarget::bare(e1),
        },
    );
    let c1 = pb.op(
        t1,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        u32_ty,
        O,
    );
    let x1 = pb.op(
        t1,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x,
            r: c1,
            ty: u32_ty,
        },
        u32_ty,
        O,
    );
    pb.terminate(t1, RTerm::Goto(BlockTarget::new(j1, vec![x1])));
    let c2 = pb.op(
        e1,
        OpKind::Const(ConstTree::Scalar {
            bits: 2,
            width: IntWidth::W32,
        }),
        u32_ty,
        O,
    );
    let x2 = pb.op(
        e1,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x,
            r: c2,
            ty: u32_ty,
        },
        u32_ty,
        O,
    );
    pb.terminate(e1, RTerm::Goto(BlockTarget::new(j1, vec![x2])));
    // Intervening StoreThrough does NOT clobber pure (non-memory-reading) diamonds.
    pb.effect(j1, OpKind::StoreThrough { ptr: mp, v: p_v1 }, O);
    let not_cond = pb.op(
        j1,
        OpKind::Unary {
            op: UnaryOp::Not,
            v: cond,
            ty: bool_ty,
        },
        bool_ty,
        O,
    );
    let t2 = pb.block();
    let e2 = pb.block();
    let j2 = pb.block();
    let p_v2 = pb.block_param(j2, u32_ty, O);
    pb.terminate(
        j1,
        RTerm::Switch {
            scrut: not_cond,
            scrut_ty: bool_ty,
            cases: vec![SwitchCase::bare(1, t2)],
            default: BlockTarget::bare(e2),
        },
    );
    let c2b = pb.op(
        t2,
        OpKind::Const(ConstTree::Scalar {
            bits: 2,
            width: IntWidth::W32,
        }),
        u32_ty,
        O,
    );
    let x2b = pb.op(
        t2,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x,
            r: c2b,
            ty: u32_ty,
        },
        u32_ty,
        O,
    );
    pb.terminate(t2, RTerm::Goto(BlockTarget::new(j2, vec![x2b])));
    let c1b = pb.op(
        e2,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        u32_ty,
        O,
    );
    let x1b = pb.op(
        e2,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x,
            r: c1b,
            ty: u32_ty,
        },
        u32_ty,
        O,
    );
    pb.terminate(e2, RTerm::Goto(BlockTarget::new(j2, vec![x1b])));
    let sum_pure = pb.op(
        j2,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: p_v1,
            r: p_v2,
            ty: u32_ty,
        },
        u32_ty,
        O,
    );
    pb.terminate(j2, RTerm::Return(Some(sum_pure)));
    let mut pfunc = pb.finish();
    pfunc.verify(table).expect("pure diamond pre-GVN verifies");
    let mut pw = Vec::new();
    run_with_interns_and_effects(&mut pfunc, table, Some(&interns), None, &mut pw);
    pfunc.verify(table).expect("pure diamond post-GVN verifies");
    let sum_op = pfunc.blocks[j2]
        .plain_ops
        .iter()
        .find(|op| op.result == Some(sum_pure))
        .expect("sum_pure");
    assert_eq!(
        sum_op.kind,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: p_v1,
            r: p_v1,
            ty: u32_ty,
        },
        "flipped pure `!cond` diamond must survive StoreThrough and CSE to p_v1"
    );
    let _ = (Proj::Deref, Root::Value(p_v1));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests Freeze shared NativeMap Probe + SlotReadRef CSE alongside mutable and non-Freeze negatives"
)]
fn gvn_native_map_freeze_shared_probe_and_slot_read_ref_cse_and_fail_closed() {
    use crate::jir::repr::{BlockTarget, Carrier, CarrierPolicy, SwitchCase};
    use crate::jir::semantic::StandardOperation;
    use crate::jir::InlineHint;
    use mires_jir_ssa::repr::{
        NativeMapAction, NativeMapKey, NativeMapMeta, NativeMapOp, NativeMapStorage,
    };

    let (mut interns, ids) = build_freeze_shared_test_interns();
    let u32_ty = ids.u32_ty;
    let bool_ty = ids.bool_ty;
    let ref_u32 = ids.ref_u32;
    let mut_ref_u32 = ids.mut_ref_u32;
    let opaque_callee = ids.opaque_callee;

    let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
    let str_ty = TypeId(700);
    let ref_str = TypeId(701);
    let owned_string_ty = TypeId(702);
    let ref_owned_string = TypeId(703);
    let freeze_map_ty = TypeId(704);
    let ref_freeze_map = TypeId(705);
    let mut_ref_freeze_map = TypeId(706);
    let non_freeze_map_ty = TypeId(707);
    let ref_non_freeze_map = TypeId(708);
    let slot_ty = TypeId(709);

    let s_string = interns.intern_str("String");
    let s_fmap = interns.intern_str("FreezeMap");
    let s_nfmap = interns.intern_str("NonFreezeMap");
    let s_as_str = interns.intern_str("as_str");
    interns.intern_type(TypeDescriptor {
        id: str_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
        js: JsFacts {
            is_freeze: true,
            ..JsFacts::plain(str_ty)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: ref_str,
        name: None,
        kind: TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, align4),
        js: JsFacts {
            is_freeze: true,
            ..JsFacts::plain(ref_str)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: owned_string_ty,
        name: Some(s_string),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 7020,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_string,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, align4),
        js: JsFacts {
            is_indirect: true,
            is_freeze: true,
            ..JsFacts::plain(owned_string_ty)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: ref_owned_string,
        name: None,
        kind: TypeKind::Reference {
            pointee: owned_string_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            is_freeze: true,
            ..JsFacts::plain(ref_owned_string)
        },
    });
    for (ty_id, name_id, is_freeze, hash) in [
        (freeze_map_ty, s_fmap, true, 7040),
        (non_freeze_map_ty, s_nfmap, false, 7070),
    ] {
        interns.intern_type(TypeDescriptor {
            id: ty_id,
            name: Some(name_id),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: name_id,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, align4),
            js: JsFacts {
                is_indirect: true,
                is_freeze,
                ..JsFacts::plain(ty_id)
            },
        });
    }
    for (id, pointee, mutable) in [
        (ref_freeze_map, freeze_map_ty, false),
        (mut_ref_freeze_map, freeze_map_ty, true),
        (ref_non_freeze_map, non_freeze_map_ty, false),
    ] {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                is_freeze: true,
                ..JsFacts::plain(id)
            },
        });
    }
    interns.intern_type(TypeDescriptor {
        id: slot_ty,
        name: None,
        kind: TypeKind::Opaque,
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts::plain(slot_ty),
    });

    let table = &interns.types;
    let policies = CarrierPolicy::BASELINE.with(Carrier::NativeMap);
    let meta = |map_ty: TypeId| NativeMapMeta {
        map_ty,
        key_ty: owned_string_ty,
        storage: NativeMapStorage::JsMap {
            val_ty: u32_ty,
            unboxed_values: false,
            preserve_key: false,
            is_btree_str: false,
        },
        checks_hash_capacity: false,
    };

    // Helper building:
    //   s1 = Probe(map, OwnedString(k))
    //   hit1 = SlotIsHit(s1)
    //   if hit1 { r1 = SlotReadRef(map, s1, read_mut); opaque_call(); } else { StoreThrough(mp, 0); }
    //   merge:
    //     k_str = NativeStrAsStr(k)
    //     s2 = Probe(map, StrRef(k_str))
    //     r2 = SlotReadRef(map, s2, read_mut)
    let run_case = |map_ref_ty: TypeId,
                    map_ty: TypeId,
                    read_mut: bool|
     -> (Func, ValueId, ValueId, ValueId, ValueId, RBlockId) {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 9810 + map_ref_ty.0 as u64 + u64::from(read_mut) * 100,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 3,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![map_ref_ty, ref_owned_string, mut_ref_u32],
                result: u32_ty,
            },
        );
        let map = b.param(map_ref_ty, O);
        let key_s = b.param(ref_owned_string, O);
        let mp = b.param(mut_ref_u32, O);
        let m = meta(map_ty);
        let ref_ty = if read_mut { mut_ref_u32 } else { ref_u32 };

        let s1 = b.op_with_carrier(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: m,
                action: NativeMapAction::Probe {
                    map,
                    key: NativeMapKey::OwnedString {
                        val: key_s,
                        preserve_orig: None,
                    },
                },
            })),
            slot_ty,
            Carrier::NativeMap,
            O,
        );
        let hit1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: m,
                action: NativeMapAction::SlotIsHit { slot: s1 },
            })),
            bool_ty,
            O,
        );
        let r1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: m,
                action: NativeMapAction::SlotReadRef {
                    map,
                    slot: s1,
                    mutable: read_mut,
                },
            })),
            ref_ty,
            O,
        );
        let bb_hit = b.block();
        let bb_miss = b.block();
        let bb_merge = b.block();
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: hit1,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase::bare(1, bb_hit)],
                default: BlockTarget::bare(bb_miss),
            },
        );
        b.effect(
            bb_hit,
            OpKind::Call {
                callee: opaque_callee,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        b.terminate(bb_hit, RTerm::Goto(BlockTarget::bare(bb_merge)));
        let zero = b.op(
            bb_miss,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        b.effect(bb_miss, OpKind::StoreThrough { ptr: mp, v: zero }, O);
        b.terminate(bb_miss, RTerm::Goto(BlockTarget::bare(bb_merge)));

        let k_str = b.op(
            bb_merge,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 7777,
                        },
                        instantiation: 0,
                    },
                    link_name: s_as_str,
                },
                args: vec![key_s],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrAsStr),
            },
            ref_str,
            O,
        );
        let s2 = b.op_with_carrier(
            bb_merge,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: m,
                action: NativeMapAction::Probe {
                    map,
                    key: NativeMapKey::StrRef { val: k_str },
                },
            })),
            slot_ty,
            Carrier::NativeMap,
            O,
        );
        let r2 = b.op(
            bb_merge,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: m,
                action: NativeMapAction::SlotReadRef {
                    map,
                    slot: s2,
                    mutable: read_mut,
                },
            })),
            ref_ty,
            O,
        );
        let v1 = b.op(bb_merge, OpKind::Deref(r1), u32_ty, O);
        let v2 = b.op(bb_merge, OpKind::Deref(r2), u32_ty, O);
        let total = b.op(
            bb_merge,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: v1,
                r: v2,
                ty: u32_ty,
            },
            u32_ty,
            O,
        );
        b.terminate(bb_merge, RTerm::Return(Some(total)));
        let mut func = b.finish();
        func.verify_carriers(table, policies)
            .expect("pre-GVN verifies");
        let mut w = Vec::new();
        run_with_interns_and_effects(&mut func, table, Some(&interns), None, &mut w);
        func.verify_carriers(table, policies)
            .expect("post-GVN verifies");
        (func, s1, s2, r1, r2, bb_merge)
    };

    // 1. Positive: `&FreezeMap` + `&String` / `StrRef(NativeStrAsStr)` CSEs BOTH Probe & immutable
    //    SlotReadRef across an intervening merge containing an opaque call and StoreThrough!
    let (pos_f, s1, _s2, r1, _r2, bb_merge) = run_case(ref_freeze_map, freeze_map_ty, false);
    let r2_op = pos_f.blocks[bb_merge]
        .plain_ops
        .iter()
        .find(|op| {
            matches!(
                &op.kind,
                OpKind::NativeMap(nm) if matches!(nm.action, NativeMapAction::SlotReadRef { .. })
            )
        })
        .expect("r2 op");
    if let OpKind::NativeMap(nm) = &r2_op.kind {
        if let NativeMapAction::SlotReadRef { slot, .. } = nm.action {
            assert_eq!(
                slot, s1,
                "StrRef(NativeStrAsStr(k)) Probe on &FreezeMap must CSE to OwnedString(k) Probe s1"
            );
        }
    }
    let add_op = pos_f.blocks[bb_merge]
        .plain_ops
        .iter()
        .find(|op| {
            matches!(
                op.kind,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    ..
                }
            )
        })
        .expect("add_op");
    let v1_val = pos_f.blocks[bb_merge]
        .plain_ops
        .iter()
        .find(|op| matches!(op.kind, OpKind::Deref(p) if p == r1))
        .and_then(|op| op.result)
        .expect("v1");
    assert_eq!(
        add_op.kind,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: v1_val,
            r: v1_val,
            ty: u32_ty,
        },
        "immutable SlotReadRef + Deref on &FreezeMap must CSE across merge/call/StoreThrough"
    );

    // 2. Negative A: `&mut FreezeMap` MUST NOT CSE Probe across a merge with opaque call / store.
    let (mut_f, ms1, ms2, _, _, m_merge) = run_case(mut_ref_freeze_map, freeze_map_ty, false);
    let mut_r2_slot = mut_f.blocks[m_merge]
        .plain_ops
        .iter()
        .find_map(|op| match &op.kind {
            OpKind::NativeMap(nm) => match nm.action {
                NativeMapAction::SlotReadRef { slot, .. } => Some(slot),
                _ => None,
            },
            _ => None,
        })
        .expect("mut_r2_slot");
    assert_eq!(
        mut_r2_slot, ms2,
        "&mut map Probe MUST NOT survive merge/opaque call to CSE with {ms1:?}"
    );

    // 3. Negative B: `&NonFreezeMap` MUST NOT CSE Probe across a merge with opaque call.
    let (nf_f, nfs1, nfs2, _, _, nf_merge) = run_case(ref_non_freeze_map, non_freeze_map_ty, false);
    let nf_r2_slot = nf_f.blocks[nf_merge]
        .plain_ops
        .iter()
        .find_map(|op| match &op.kind {
            OpKind::NativeMap(nm) => match nm.action {
                NativeMapAction::SlotReadRef { slot, .. } => Some(slot),
                _ => None,
            },
            _ => None,
        })
        .expect("nf_r2_slot");
    assert_eq!(
        nf_r2_slot, nfs2,
        "&NonFreezeMap Probe MUST NOT survive merge/opaque call to CSE with {nfs1:?}"
    );

    // 4. Negative C: mutable `SlotReadRef { mutable: true }` MUST NEVER CSE even on same slot!
    let (mut_slot_f, _, _, mr1, mr2, ms_merge) = run_case(ref_freeze_map, freeze_map_ty, true);
    let deref_ptrs: Vec<ValueId> = mut_slot_f.blocks[ms_merge]
        .plain_ops
        .iter()
        .filter_map(|op| match op.kind {
            OpKind::Deref(p) => Some(p),
            _ => None,
        })
        .collect();
    assert_eq!(
        deref_ptrs,
        vec![mr1, mr2],
        "mutable SlotReadRef must NEVER CSE with another SlotReadRef"
    );
}

#[test]
fn wave9c_diamond_cse_expands_live_outer_field_and_deref_and_fails_closed() {
    use crate::jir::repr::{BlockTarget, SwitchCase};
    use crate::jir::InlineHint;

    // Build indirect struct types `Inner { val: u32 }` (reusing `freeze_struct` / `ref_freeze`)
    // and `Outer { inner: &Inner, alt: u32 }`:
    // Diamond 1 computes `inner = Field(outer, 0); res = Field(Deref(inner), 0)` inside arm A;
    // then `join1` loads `outer_inner = Field(outer, 0)` outside Diamond 2;
    // Diamond 2 computes `res2 = Field(Deref(outer_inner), 0)` inside arm A.
    // Without an intervening write, `try_expand_live_outer_diamond_load` expands `outer_inner` ->
    // `Field(outer, 0)` so Diamond 2 CSEs to `y1`; with a `StoreThrough` in `join1` (even if
    // `outer_inner` was loaded BEFORE the store!), Diamond 2 MUST fail closed and NOT CSE.
    let (mut interns, ids) = build_freeze_shared_test_interns();
    let u32_ty = ids.u32_ty;
    let inner_ty = ids.freeze_struct;
    let ref_inner = ids.ref_freeze;
    let mut_ref_u32 = ids.mut_ref_u32;
    let outer_ty = TypeId(390);
    let align8 = std::num::NonZeroU64::new(8).expect("non-zero");
    let f_inner = interns.intern_str("inner");
    let f_alt = interns.intern_str("alt");
    let outer_name = interns.intern_str("Outer");
    let mut outer_js = base_js(outer_ty);
    outer_js.is_indirect = true;
    outer_js.needs_clone = true;
    interns.intern_type(TypeDescriptor {
        id: outer_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 9921,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: outer_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_inner),
                        ty: ref_inner,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_alt),
                        ty: u32_ty,
                        offset: 8,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, align8),
        js: outer_js,
    });
    let table = &interns.types;
    assert!(table.is_indirect(inner_ty));
    assert!(table.is_indirect(outer_ty));

    let run_case = |store_after_outer_load: bool| -> (Func, ValueId, ValueId, RBlockId) {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 9930 + u64::from(store_after_outer_load),
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 3,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![u32_ty, outer_ty, mut_ref_u32],
                result: u32_ty,
            },
        );
        let tag = b.param(u32_ty, O);
        let outer = b.param(outer_ty, O);
        let mp = b.param(mut_ref_u32, O);

        // Diamond 1: if (tag == 0) { (*outer.inner).val } else { outer.alt }
        let a1 = b.block();
        let b1 = b.block();
        let join1 = b.block();
        let y1 = b.block_param(join1, u32_ty, O);
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: tag,
                scrut_ty: u32_ty,
                cases: vec![SwitchCase::bare(0, a1)],
                default: BlockTarget::bare(b1),
            },
        );
        let inner1 = b.op(
            a1,
            OpKind::Field {
                base: outer,
                variant: None,
                field: 0,
            },
            ref_inner,
            O,
        );
        let deref1 = b.op(a1, OpKind::Deref(inner1), inner_ty, O);
        let val1 = b.op(
            a1,
            OpKind::Field {
                base: deref1,
                variant: None,
                field: 0,
            },
            u32_ty,
            O,
        );
        b.terminate(a1, RTerm::Goto(BlockTarget::new(join1, vec![val1])));
        let alt1 = b.op(
            b1,
            OpKind::Field {
                base: outer,
                variant: None,
                field: 1,
            },
            u32_ty,
            O,
        );
        b.terminate(b1, RTerm::Goto(BlockTarget::new(join1, vec![alt1])));

        // Outer load in `join1` (just like `g = f["schema"]` between diamonds in `place_nodes`):
        let outer_inner = b.op(
            join1,
            OpKind::Field {
                base: outer,
                variant: None,
                field: 0,
            },
            ref_inner,
            O,
        );
        if store_after_outer_load {
            let c7 = b.op(
                join1,
                OpKind::Const(ConstTree::Scalar {
                    bits: 7,
                    width: IntWidth::W32,
                }),
                u32_ty,
                O,
            );
            b.effect(join1, OpKind::StoreThrough { ptr: mp, v: c7 }, O);
        }

        // Diamond 2: if (tag == 0) { (*outer_inner).val } else { outer.alt }
        let a2 = b.block();
        let b2 = b.block();
        let join2 = b.block();
        let y2 = b.block_param(join2, u32_ty, O);
        b.terminate(
            join1,
            RTerm::Switch {
                scrut: tag,
                scrut_ty: u32_ty,
                cases: vec![SwitchCase::bare(0, a2)],
                default: BlockTarget::bare(b2),
            },
        );
        let deref2 = b.op(a2, OpKind::Deref(outer_inner), inner_ty, O);
        let val2 = b.op(
            a2,
            OpKind::Field {
                base: deref2,
                variant: None,
                field: 0,
            },
            u32_ty,
            O,
        );
        b.terminate(a2, RTerm::Goto(BlockTarget::new(join2, vec![val2])));
        let alt2 = b.op(
            b2,
            OpKind::Field {
                base: outer,
                variant: None,
                field: 1,
            },
            u32_ty,
            O,
        );
        b.terminate(b2, RTerm::Goto(BlockTarget::new(join2, vec![alt2])));

        let sum = b.op(
            join2,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: y1,
                r: y2,
                ty: u32_ty,
            },
            u32_ty,
            O,
        );
        b.terminate(join2, RTerm::Return(Some(sum)));

        let mut func = b.finish();
        func.verify(table).expect("pre-GVN verifies");
        let mut w = Vec::new();
        run_with_interns_and_effects(&mut func, table, Some(&interns), None, &mut w);
        func.verify(table).expect("post-GVN verifies");
        (func, y1, y2, join2)
    };

    // 1. Positive: clean outer `outer_inner = outer.inner` expands so Diamond 2 CSEs to `y1`.
    let (clean_f, y1, _, join2) = run_case(false);
    assert_eq!(
        clean_f.blocks[join2].plain_ops[0].kind,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: y1,
            r: y1,
            ty: u32_ty,
        },
        "outer-loaded live field inside Diamond 2 must normalize to match Diamond 1"
    );

    // 2. Negative (fail closed): intervening `StoreThrough` clears `loads` and `diamond_loads`.
    let (dirty_f, dy1, dy2, djoin2) = run_case(true);
    assert_eq!(
        dirty_f.blocks[djoin2].plain_ops[0].kind,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: dy1,
            r: dy2,
            ty: u32_ty,
        },
        "StoreThrough between diamonds must invalidate outer-load expansion and diamond CSE"
    );
}

struct IndirectDerefTestEnv {
    interns: Interns,
    u32_ty: TypeId,
    bool_ty: TypeId,
    ref_u32: TypeId,
    ref_str: TypeId,
    owned_string_ty: TypeId,
    ref_owned_string: TypeId,
    set_u32_ty: TypeId,
    ref_set_u32: TypeId,
    set_str_ty: TypeId,
    ref_set_str: TypeId,
    /// `is_indirect: true, needs_clone: true`: `struct CopyItem { id: String, score: u32 }`
    copy_item_ty: TypeId,
    ref_copy_item: TypeId,
    /// `is_indirect: true, needs_clone: false`: `struct OwnedItem { id: String, score: u32 }`
    owned_item_ty: TypeId,
    ref_owned_item: TypeId,
    mut_ref_owned_item: TypeId,
    as_str_callee: RCallee,
    opaque_callee: RCallee,
}

fn intern_indirect_deref_primitives(
    interns: &mut Interns,
    ids: (TypeId, TypeId, TypeId, TypeId, TypeId, TypeId, TypeId),
) {
    let (u32_ty, bool_ty, ref_u32, str_ty, ref_str, owned_string_ty, ref_owned_string) = ids;
    let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
    let s_string = interns.intern_str("String");
    let mut u32_js = base_js(u32_ty);
    u32_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    u32_js.is_freeze = true;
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
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: JsFacts {
            is_freeze: true,
            ..base_js(bool_ty)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: ref_u32,
        name: None,
        kind: TypeKind::Reference {
            pointee: u32_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            is_freeze: true,
            ..base_js(ref_u32)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: str_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
        js: JsFacts {
            is_freeze: true,
            ..base_js(str_ty)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: ref_str,
        name: None,
        kind: TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, align4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Str),
            is_freeze: true,
            ..base_js(ref_str)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: owned_string_ty,
        name: Some(s_string),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 8050,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_string,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, align4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: false,
            is_freeze: true,
            ..base_js(owned_string_ty)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: ref_owned_string,
        name: None,
        kind: TypeKind::Reference {
            pointee: owned_string_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            is_freeze: true,
            ..base_js(ref_owned_string)
        },
    });
}

fn build_indirect_deref_test_env() -> IndirectDerefTestEnv {
    let mut interns = Interns::new();
    let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
    let u32_ty = TypeId(800);
    let bool_ty = TypeId(801);
    let ref_u32 = TypeId(802);
    let str_ty = TypeId(803);
    let ref_str = TypeId(804);
    let owned_string_ty = TypeId(805);
    let ref_owned_string = TypeId(806);
    let set_u32_ty = TypeId(807);
    let ref_set_u32 = TypeId(808);
    let set_str_ty = TypeId(809);
    let ref_set_str = TypeId(810);
    let copy_item_ty = TypeId(811);
    let ref_copy_item = TypeId(812);
    let mut_ref_copy_item = TypeId(813);
    let owned_item_ty = TypeId(814);
    let ref_owned_item = TypeId(815);
    let mut_ref_owned_item = TypeId(816);

    intern_indirect_deref_primitives(
        &mut interns,
        (
            u32_ty,
            bool_ty,
            ref_u32,
            str_ty,
            ref_str,
            owned_string_ty,
            ref_owned_string,
        ),
    );

    let s_set_u32 = interns.intern_str("HashSetU32");
    let s_set_str = interns.intern_str("HashSetStr");
    let s_copy_item = interns.intern_str("CopyItem");
    let s_owned_item = interns.intern_str("OwnedItem");
    let f_id = interns.intern_str("id");
    let f_score = interns.intern_str("score");
    let s_as_str = interns.intern_str("as_str");
    let s_opaque = interns.intern_str("opaque_mut");

    for (set_ty, ref_set_ty, name, hash) in [
        (set_u32_ty, ref_set_u32, s_set_u32, 8070),
        (set_str_ty, ref_set_str, s_set_str, 8090),
    ] {
        interns.intern_type(TypeDescriptor {
            id: set_ty,
            name: Some(name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, align4),
            js: JsFacts {
                is_indirect: true,
                is_freeze: true,
                ..base_js(set_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: ref_set_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: set_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                is_freeze: true,
                ..base_js(ref_set_ty)
            },
        });
    }
    for (item_ty, ref_ty, mut_ref_ty, name, needs_clone, hash) in [
        (
            copy_item_ty,
            ref_copy_item,
            mut_ref_copy_item,
            s_copy_item,
            true,
            8110,
        ),
        (
            owned_item_ty,
            ref_owned_item,
            mut_ref_owned_item,
            s_owned_item,
            false,
            8140,
        ),
    ] {
        interns.intern_type(TypeDescriptor {
            id: item_ty,
            name: Some(name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_id),
                            ty: owned_string_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_score),
                            ty: u32_ty,
                            offset: 12,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, align4),
            js: JsFacts {
                is_indirect: true,
                needs_clone,
                is_freeze: false,
                ..base_js(item_ty)
            },
        });
        for (rid, mutable) in [(ref_ty, false), (mut_ref_ty, true)] {
            interns.intern_type(TypeDescriptor {
                id: rid,
                name: None,
                kind: TypeKind::Reference {
                    pointee: item_ty,
                    mutable,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    is_freeze: true,
                    ..base_js(rid)
                },
            });
        }
    }

    IndirectDerefTestEnv {
        interns,
        u32_ty,
        bool_ty,
        ref_u32,
        ref_str,
        owned_string_ty,
        ref_owned_string,
        set_u32_ty,
        ref_set_u32,
        set_str_ty,
        ref_set_str,
        copy_item_ty,
        ref_copy_item,
        owned_item_ty,
        ref_owned_item,
        mut_ref_owned_item,
        as_str_callee: RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 8901,
                },
                instantiation: 0,
            },
            link_name: s_as_str,
        },
        opaque_callee: RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 8902,
                },
                instantiation: 0,
            },
            link_name: s_opaque,
        },
    }
}

fn count_derefs(func: &Func) -> usize {
    func.blocks
        .iter()
        .map(|b| {
            b.plain_ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::Deref(_)))
                .count()
        })
        .sum()
}

#[test]
fn indirect_deref_cse_case1_readonly_across_native_map_has() {
    use crate::jir::semantic::StandardOperation;
    use mires_jir_ssa::repr::{
        NativeMapAction, NativeMapKey, NativeMapMeta, NativeMapOp, NativeMapStorage,
    };

    let env = build_indirect_deref_test_env();
    let table = &env.interns.types;
    let set_meta = NativeMapMeta {
        map_ty: env.set_str_ty,
        key_ty: env.owned_string_ty,
        storage: NativeMapStorage::JsSet,
        checks_hash_capacity: false,
    };

    // Two read-only `Deref(ptr)` of a `Copy` (`is_indirect && needs_clone`) struct across
    // `BorrowView(Field(id), mutable: false) -> NativeStrAsStr -> NativeMap::Has` and a
    // dominated `Switch(has)` branch.
    let build_fn = || {
        let mut b = builder(vec![env.ref_copy_item, env.ref_set_str], env.u32_ty);
        let entry = FuncBuilder::ENTRY;
        let then_bb = b.block();
        let else_bb = b.block();
        let elem_ptr = b.param(env.ref_copy_item, O);
        let set = b.param(env.ref_set_str, O);

        let obj1 = b.op(entry, OpKind::Deref(elem_ptr), env.copy_item_ty, O);
        let id_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(obj1),
                path: vec![Proj::Field {
                    field: 0,
                    ty: env.owned_string_ty,
                }],
                mutable: false,
            },
            env.ref_owned_string,
            O,
        );
        let id_str = b.op(
            entry,
            OpKind::Call {
                callee: env.as_str_callee,
                args: vec![id_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrAsStr),
            },
            env.ref_str,
            O,
        );
        let has = b.op(
            entry,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: set_meta,
                action: NativeMapAction::Has {
                    map: set,
                    key: NativeMapKey::StrRef { val: id_str },
                },
            })),
            env.bool_ty,
            O,
        );
        // Same-block second read-only deref after `NativeMap::Has`.
        let obj2 = b.op(entry, OpKind::Deref(elem_ptr), env.copy_item_ty, O);
        let s2 = b.op(
            entry,
            OpKind::Field {
                base: obj2,
                variant: None,
                field: 1,
            },
            env.u32_ty,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: has,
                scrut_ty: env.bool_ty,
                cases: vec![SwitchCase::bare(1, then_bb)],
                default: BlockTarget::bare(else_bb),
            },
        );
        // Dominated-branch third read-only deref.
        let obj3 = b.op(then_bb, OpKind::Deref(elem_ptr), env.copy_item_ty, O);
        let s3 = b.op(
            then_bb,
            OpKind::Field {
                base: obj3,
                variant: None,
                field: 1,
            },
            env.u32_ty,
            O,
        );
        let sum = b.op(
            then_bb,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: s2,
                r: s3,
                ty: env.u32_ty,
            },
            env.u32_ty,
            O,
        );
        b.terminate(then_bb, RTerm::Return(Some(sum)));
        b.terminate(else_bb, RTerm::Return(Some(s2)));
        (b.finish(), obj1, s2, then_bb)
    };

    // Standard mode: CSEs both `obj2` and `obj3` to `obj1`, then DCE sweeps to 1 `Deref`.
    let (mut func, obj1, s2, then_bb) = build_fn();
    func.verify(table).expect("pre-GVN verifies");
    let mut w = Vec::new();
    assert!(run_with_interns_and_effects(
        &mut func,
        table,
        Some(&env.interns),
        None,
        &mut w,
    ));
    func.verify(table).expect("post-GVN verifies");
    let entry_field = func.blocks[FuncBuilder::ENTRY]
        .plain_ops
        .iter()
        .find(|op| op.result == Some(s2))
        .expect("s2 field op");
    assert_eq!(
        entry_field.kind,
        OpKind::Field {
            base: obj1,
            variant: None,
            field: 1,
        },
        "second read-only indirect Deref across NativeMap::Has must CSE to obj1"
    );
    let then_field_base = func.blocks[then_bb]
        .plain_ops
        .iter()
        .find_map(|op| match op.kind {
            OpKind::Field { base, .. } => Some(base),
            _ => None,
        })
        .expect("then_bb field op");
    assert_eq!(
        then_field_base, obj1,
        "dominated read-only indirect Deref in then_bb must CSE to obj1"
    );
    assert!(dce::run_with(
        &mut func,
        table,
        &dce::Options::default(),
        &mut w,
    ));
    func.verify(table).expect("post-DCE verifies");
    assert_eq!(
        count_derefs(&func),
        1,
        "DCE must leave a single indirect Deref after Case 1 CSE"
    );

    // Dynamic witness mode must not emit an invalid scalar shadow check on indirect structs.
    let (mut dw_func, dw_obj1, dw_s2, _) = build_fn();
    let mut dw_w = Vec::new();
    assert!(run_with_dynamic_witness(
        &mut dw_func,
        table,
        Some(&env.interns),
        None,
        &mut dw_w,
        true,
    ));
    dw_func.verify(table).expect("dynamic-witness GVN verifies");
    let dw_field = dw_func.blocks[FuncBuilder::ENTRY]
        .plain_ops
        .iter()
        .find(|op| op.result == Some(dw_s2))
        .expect("dw s2 field op");
    assert_eq!(
        dw_field.kind,
        OpKind::Field {
            base: dw_obj1,
            variant: None,
            field: 1,
        },
        "dynamic-witness mode must still CSE indirect Deref without emitting bogus checks"
    );
}

#[test]
fn indirect_deref_cse_case2_dead_readonly_handoff_across_branch_and_same_block() {
    use mires_jir_ssa::repr::{
        NativeMapAction, NativeMapKey, NativeMapMeta, NativeMapOp, NativeMapStorage,
    };

    let env = build_indirect_deref_test_env();
    let table = &env.interns.types;
    let set_u32_meta = NativeMapMeta {
        map_ty: env.set_u32_ty,
        key_ty: env.u32_ty,
        storage: NativeMapStorage::JsSet,
        checks_hash_capacity: false,
    };
    // 1. Positive Case 2 (Sub-pass 1B): `Field(Deref(ptr), score)` -> `NativeMap::Has` ->
    //    `if (has) { return Deref(ptr); }` on a `!needs_clone` indirect struct.
    {
        let mut b = builder(
            vec![env.ref_owned_item, env.ref_set_u32, env.owned_item_ty],
            env.owned_item_ty,
        );
        let entry = FuncBuilder::ENTRY;
        let then_bb = b.block();
        let else_bb = b.block();
        let elem_ptr = b.param(env.ref_owned_item, O);
        let set = b.param(env.ref_set_u32, O);
        let fallback = b.param(env.owned_item_ty, O);

        let obj1 = b.op(entry, OpKind::Deref(elem_ptr), env.owned_item_ty, O);
        let key = b.op(
            entry,
            OpKind::Field {
                base: obj1,
                variant: None,
                field: 1,
            },
            env.u32_ty,
            O,
        );
        let has = b.op(
            entry,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: set_u32_meta,
                action: NativeMapAction::Has {
                    map: set,
                    key: NativeMapKey::Direct {
                        val: key,
                        is_bool: false,
                    },
                },
            })),
            env.bool_ty,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: has,
                scrut_ty: env.bool_ty,
                cases: vec![SwitchCase::bare(1, then_bb)],
                default: BlockTarget::bare(else_bb),
            },
        );
        let obj2 = b.op(then_bb, OpKind::Deref(elem_ptr), env.owned_item_ty, O);
        b.terminate(then_bb, RTerm::Return(Some(obj2)));
        b.terminate(else_bb, RTerm::Return(Some(fallback)));

        let mut func = b.finish();
        func.verify(table).expect("pre-GVN verifies");
        let mut w = Vec::new();
        assert!(run_with_interns_and_effects(
            &mut func,
            table,
            Some(&env.interns),
            None,
            &mut w,
        ));
        func.verify(table).expect("post-GVN verifies");
        assert_eq!(
            func.blocks[then_bb].term,
            RTerm::Return(Some(obj1)),
            "dead read-only indirect Deref must hand off to surviving return across NativeMap::Has"
        );
        assert!(dce::run_with(
            &mut func,
            table,
            &dce::Options::default(),
            &mut w,
        ));
        func.verify(table).expect("post-DCE verifies");
        assert_eq!(
            count_derefs(&func),
            1,
            "only one Deref must remain after DCE"
        );
    }

    // 2. Positive Case 2 same-block for `needs_clone == true` (`CopyItem`): unconditional same-block
    //    hand-off never hoists cloning out of a branch.
    {
        let mut b = builder(vec![env.ref_copy_item], env.copy_item_ty);
        let entry = FuncBuilder::ENTRY;
        let elem_ptr = b.param(env.ref_copy_item, O);
        let obj1 = b.op(entry, OpKind::Deref(elem_ptr), env.copy_item_ty, O);
        let _score = b.op(
            entry,
            OpKind::Field {
                base: obj1,
                variant: None,
                field: 1,
            },
            env.u32_ty,
            O,
        );
        let obj2 = b.op(entry, OpKind::Deref(elem_ptr), env.copy_item_ty, O);
        let copied = b.op(entry, OpKind::Copy(obj2), env.copy_item_ty, O);
        b.terminate(entry, RTerm::Return(Some(copied)));

        let mut func = b.finish();
        func.verify(table).expect("pre-GVN verifies");
        let mut w = Vec::new();
        assert!(run_with_interns_and_effects(
            &mut func,
            table,
            Some(&env.interns),
            None,
            &mut w,
        ));
        func.verify(table).expect("post-GVN verifies");
        let copy_op = func.blocks[entry]
            .plain_ops
            .iter()
            .find(|op| op.result == Some(copied))
            .expect("copied op");
        assert_eq!(
            copy_op.kind,
            OpKind::Copy(obj1),
            "same-block Case 2 hand-off for needs_clone struct must forward Copy(obj2) -> Copy(obj1)"
        );
    }
}

#[test]
fn indirect_deref_cse_case2_inside_loop_with_borrow_as_str() {
    use crate::jir::semantic::StandardOperation;
    use mires_jir_ssa::repr::{
        NativeMapAction, NativeMapKey, NativeMapMeta, NativeMapOp, NativeMapStorage,
    };

    let env = build_indirect_deref_test_env();
    let table = &env.interns.types;
    let set_str_meta = NativeMapMeta {
        map_ty: env.set_str_ty,
        key_ty: env.owned_string_ty,
        storage: NativeMapStorage::JsSet,
        checks_hash_capacity: false,
    };

    // Positive Case 2 inside a loop body with `BorrowView -> NativeStrAsStr -> NativeMap::Has`:
    // `obj1` is defined in `loop_hdr`, `then_bb` has single pred `loop_hdr` (same merge_epoch).
    let mut b = builder(
        vec![
            env.ref_owned_item,
            env.ref_set_str,
            env.owned_item_ty,
            env.bool_ty,
        ],
        env.owned_item_ty,
    );
    let entry = FuncBuilder::ENTRY;
    let loop_hdr = b.block();
    let then_bb = b.block();
    let latch_bb = b.block();
    let exit_bb = b.block();
    let elem_ptr = b.param(env.ref_owned_item, O);
    let set = b.param(env.ref_set_str, O);
    let fallback = b.param(env.owned_item_ty, O);
    let keep_going = b.param(env.bool_ty, O);

    b.terminate(entry, RTerm::Goto(BlockTarget::bare(loop_hdr)));
    let obj1 = b.op(loop_hdr, OpKind::Deref(elem_ptr), env.owned_item_ty, O);
    let id_ref = b.op(
        loop_hdr,
        OpKind::BorrowView {
            root: Root::Value(obj1),
            path: vec![Proj::Field {
                field: 0,
                ty: env.owned_string_ty,
            }],
            mutable: false,
        },
        env.ref_owned_string,
        O,
    );
    let id_str = b.op(
        loop_hdr,
        OpKind::Call {
            callee: env.as_str_callee,
            args: vec![id_ref],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeStrAsStr),
        },
        env.ref_str,
        O,
    );
    let has = b.op(
        loop_hdr,
        OpKind::NativeMap(Box::new(NativeMapOp {
            meta: set_str_meta,
            action: NativeMapAction::Has {
                map: set,
                key: NativeMapKey::StrRef { val: id_str },
            },
        })),
        env.bool_ty,
        O,
    );
    b.terminate(
        loop_hdr,
        RTerm::Switch {
            scrut: has,
            scrut_ty: env.bool_ty,
            cases: vec![SwitchCase::bare(1, then_bb)],
            default: BlockTarget::bare(latch_bb),
        },
    );
    let obj2 = b.op(then_bb, OpKind::Deref(elem_ptr), env.owned_item_ty, O);
    b.terminate(then_bb, RTerm::Return(Some(obj2)));
    b.terminate(
        latch_bb,
        RTerm::Switch {
            scrut: keep_going,
            scrut_ty: env.bool_ty,
            cases: vec![SwitchCase::bare(1, loop_hdr)],
            default: BlockTarget::bare(exit_bb),
        },
    );
    b.terminate(exit_bb, RTerm::Return(Some(fallback)));

    let mut func = b.finish();
    func.verify(table).expect("pre-GVN verifies");
    let mut w = Vec::new();
    assert!(run_with_interns_and_effects(
        &mut func,
        table,
        Some(&env.interns),
        None,
        &mut w,
    ));
    func.verify(table).expect("post-GVN verifies");
    assert_eq!(
        func.blocks[then_bb].term,
        RTerm::Return(Some(obj1)),
        "in-loop single-pred Case 2 hand-off must CSE obj2 to obj1"
    );
}

#[test]
fn indirect_deref_cse_fails_closed_on_cloning_mutation_and_clobbers() {
    use mires_jir_ssa::repr::{
        NativeMapAction, NativeMapKey, NativeMapMeta, NativeMapOp, NativeMapStorage,
    };

    let env = build_indirect_deref_test_env();
    let table = &env.interns.types;
    let set_u32_meta = NativeMapMeta {
        map_ty: env.set_u32_ty,
        key_ty: env.u32_ty,
        storage: NativeMapStorage::JsSet,
        checks_hash_capacity: false,
    };

    // 1. Negative: `Copy` (`is_indirect && needs_clone`) struct where the second `Deref` is
    //    mutated (`SetField`) across a conditional branch MUST NOT CSE / hoist cloning.
    {
        let mut b = builder(
            vec![env.ref_copy_item, env.ref_set_u32, env.copy_item_ty],
            env.copy_item_ty,
        );
        let entry = FuncBuilder::ENTRY;
        let then_bb = b.block();
        let else_bb = b.block();
        let elem_ptr = b.param(env.ref_copy_item, O);
        let set = b.param(env.ref_set_u32, O);
        let fallback = b.param(env.copy_item_ty, O);

        let obj1 = b.op(entry, OpKind::Deref(elem_ptr), env.copy_item_ty, O);
        let key = b.op(
            entry,
            OpKind::Field {
                base: obj1,
                variant: None,
                field: 1,
            },
            env.u32_ty,
            O,
        );
        let has = b.op(
            entry,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: set_u32_meta,
                action: NativeMapAction::Has {
                    map: set,
                    key: NativeMapKey::Direct {
                        val: key,
                        is_bool: false,
                    },
                },
            })),
            env.bool_ty,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: has,
                scrut_ty: env.bool_ty,
                cases: vec![SwitchCase::bare(1, then_bb)],
                default: BlockTarget::bare(else_bb),
            },
        );
        let obj2 = b.op(then_bb, OpKind::Deref(elem_ptr), env.copy_item_ty, O);
        let c99 = b.op(
            then_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 99,
                width: IntWidth::W32,
            }),
            env.u32_ty,
            O,
        );
        b.effect(
            then_bb,
            OpKind::SetField {
                base: obj2,
                variant: None,
                field: 1,
                v: c99,
            },
            O,
        );
        b.terminate(then_bb, RTerm::Return(Some(obj2)));
        b.terminate(else_bb, RTerm::Return(Some(fallback)));

        let mut func = b.finish();
        func.verify(table).expect("pre-GVN verifies");
        let mut w = Vec::new();
        assert!(
            !run_with_interns_and_effects(&mut func, table, Some(&env.interns), None, &mut w),
            "needs_clone indirect Deref mutated in conditional branch must NOT CSE across branch"
        );
        assert_eq!(func.blocks[then_bb].term, RTerm::Return(Some(obj2)));
    }

    // 2. Negative: both `Deref(ptr)` escape or are mutated (`let mut a = *p; let mut b = *p; a.x = 1;`)
    //    MUST NEVER CSE (even for `!needs_clone`).
    for (item_ty, ptr_ty) in [
        (env.copy_item_ty, env.ref_copy_item),
        (env.owned_item_ty, env.ref_owned_item),
    ] {
        let mut b = builder(vec![ptr_ty], env.u32_ty);
        let entry = FuncBuilder::ENTRY;
        let ptr = b.param(ptr_ty, O);
        let a = b.op(entry, OpKind::Deref(ptr), item_ty, O);
        let b_val = b.op(entry, OpKind::Deref(ptr), item_ty, O);
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            env.u32_ty,
            O,
        );
        b.effect(
            entry,
            OpKind::SetField {
                base: a,
                variant: None,
                field: 1,
                v: one,
            },
            O,
        );
        let score = b.op(
            entry,
            OpKind::Field {
                base: b_val,
                variant: None,
                field: 1,
            },
            env.u32_ty,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(score)));

        let mut func = b.finish();
        func.verify(table).expect("pre-GVN verifies");
        let mut w = Vec::new();
        assert!(
            !run_with_interns_and_effects(&mut func, table, Some(&env.interns), None, &mut w),
            "mutated first Deref `a` must NEVER CSE with second Deref `b`"
        );
        let field_op = func.blocks[entry]
            .plain_ops
            .iter()
            .find(|op| op.result == Some(score))
            .expect("score op");
        assert_eq!(
            field_op.kind,
            OpKind::Field {
                base: b_val,
                variant: None,
                field: 1,
            }
        );
    }
}

#[test]
fn indirect_deref_cse_fails_closed_on_store_through_and_mutating_call() {
    let env = build_indirect_deref_test_env();
    let table = &env.interns.types;

    // 1. Negative: intervening `StoreThrough` invalidates cached indirect `Deref`.
    {
        let mut b = builder(vec![env.mut_ref_owned_item, env.owned_item_ty], env.u32_ty);
        let entry = FuncBuilder::ENTRY;
        let mut_ptr = b.param(env.mut_ref_owned_item, O);
        let replacement = b.param(env.owned_item_ty, O);
        let obj1 = b.op(entry, OpKind::Deref(mut_ptr), env.owned_item_ty, O);
        let s1 = b.op(
            entry,
            OpKind::Field {
                base: obj1,
                variant: None,
                field: 1,
            },
            env.u32_ty,
            O,
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: mut_ptr,
                v: replacement,
            },
            O,
        );
        let obj2 = b.op(entry, OpKind::Deref(mut_ptr), env.owned_item_ty, O);
        let s2 = b.op(
            entry,
            OpKind::Field {
                base: obj2,
                variant: None,
                field: 1,
            },
            env.u32_ty,
            O,
        );
        let sum = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: s1,
                r: s2,
                ty: env.u32_ty,
            },
            env.u32_ty,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));

        let mut func = b.finish();
        func.verify(table).expect("pre-GVN verifies");
        let mut w = Vec::new();
        assert!(
            !run_with_interns_and_effects(&mut func, table, Some(&env.interns), None, &mut w),
            "intervening StoreThrough must invalidate cached indirect Deref"
        );
        let s2_op = func.blocks[entry]
            .plain_ops
            .iter()
            .find(|op| op.result == Some(s2))
            .expect("s2 op");
        assert_eq!(
            s2_op.kind,
            OpKind::Field {
                base: obj2,
                variant: None,
                field: 1,
            }
        );
    }

    // 2. Negative: intervening mutating `Call` invalidates cached indirect `Deref`.
    {
        let mut b = builder(vec![env.mut_ref_owned_item], env.u32_ty);
        let entry = FuncBuilder::ENTRY;
        let mut_ptr = b.param(env.mut_ref_owned_item, O);
        let obj1 = b.op(entry, OpKind::Deref(mut_ptr), env.owned_item_ty, O);
        let s1 = b.op(
            entry,
            OpKind::Field {
                base: obj1,
                variant: None,
                field: 1,
            },
            env.u32_ty,
            O,
        );
        b.effect(
            entry,
            OpKind::Call {
                callee: env.opaque_callee,
                args: vec![mut_ptr],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        let obj2 = b.op(entry, OpKind::Deref(mut_ptr), env.owned_item_ty, O);
        let s2 = b.op(
            entry,
            OpKind::Field {
                base: obj2,
                variant: None,
                field: 1,
            },
            env.u32_ty,
            O,
        );
        let sum = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: s1,
                r: s2,
                ty: env.u32_ty,
            },
            env.u32_ty,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));

        let mut func = b.finish();
        func.verify(table).expect("pre-GVN verifies");
        let mut w = Vec::new();
        assert!(
            !run_with_interns_and_effects(&mut func, table, Some(&env.interns), None, &mut w),
            "intervening mutating Call must invalidate cached indirect Deref"
        );
        let s2_op = func.blocks[entry]
            .plain_ops
            .iter()
            .find(|op| op.result == Some(s2))
            .expect("s2 op");
        assert_eq!(
            s2_op.kind,
            OpKind::Field {
                base: obj2,
                variant: None,
                field: 1,
            }
        );
    }
}

#[test]
fn indirect_deref_cse_fails_closed_on_live_alias_loop_header_and_double_handoff() {
    let env = build_indirect_deref_test_env();
    let table = &env.interns.types;

    // 1. Negative: surviving immutable borrow alias `r1` from `obj1` read AFTER `obj2` is mutated
    //    MUST block Case 2 hand-off.
    {
        let mut b = builder(vec![env.ref_owned_item], env.u32_ty);
        let entry = FuncBuilder::ENTRY;
        let ptr = b.param(env.ref_owned_item, O);
        let obj1 = b.op(entry, OpKind::Deref(ptr), env.owned_item_ty, O);
        let r1 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(obj1),
                path: vec![Proj::Field {
                    field: 1,
                    ty: env.u32_ty,
                }],
                mutable: false,
            },
            env.ref_u32,
            O,
        );
        let obj2 = b.op(entry, OpKind::Deref(ptr), env.owned_item_ty, O);
        let c99 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 99,
                width: IntWidth::W32,
            }),
            env.u32_ty,
            O,
        );
        b.effect(
            entry,
            OpKind::SetField {
                base: obj2,
                variant: None,
                field: 1,
                v: c99,
            },
            O,
        );
        let after = b.op(entry, OpKind::Deref(r1), env.u32_ty, O);
        b.terminate(entry, RTerm::Return(Some(after)));

        let mut func = b.finish();
        func.verify(table).expect("pre-GVN verifies");
        let mut w = Vec::new();
        assert!(
            !run_with_interns_and_effects(&mut func, table, Some(&env.interns), None, &mut w),
            "live BorrowView alias past obj2 must block Case 2 hand-off"
        );
    }

    // 2. Negative: loop-outer `obj1` (entry) MUST NOT hand off via Case 2 to loop-inner escaping
    //    `obj2` (even when the loop has no memory mutations so `LoadClearMode::None` preserves loads).
    {
        let mut b = builder(vec![env.ref_owned_item, env.bool_ty], env.owned_item_ty);
        let entry = FuncBuilder::ENTRY;
        let loop_hdr = b.block();
        let exit_bb = b.block();
        let ptr = b.param(env.ref_owned_item, O);
        let keep_going = b.param(env.bool_ty, O);
        let exit_val = b.block_param(exit_bb, env.owned_item_ty, O);

        let obj1 = b.op(entry, OpKind::Deref(ptr), env.owned_item_ty, O);
        let _s1 = b.op(
            entry,
            OpKind::Field {
                base: obj1,
                variant: None,
                field: 1,
            },
            env.u32_ty,
            O,
        );
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(loop_hdr)));
        let obj2 = b.op(loop_hdr, OpKind::Deref(ptr), env.owned_item_ty, O);
        b.terminate(
            loop_hdr,
            RTerm::Switch {
                scrut: keep_going,
                scrut_ty: env.bool_ty,
                cases: vec![SwitchCase::bare(1, loop_hdr)],
                default: BlockTarget::new(exit_bb, vec![obj2]),
            },
        );
        b.terminate(exit_bb, RTerm::Return(Some(exit_val)));

        let mut func = b.finish();
        func.verify(table).expect("pre-GVN verifies");
        let mut w = Vec::new();
        assert!(
            !run_with_interns_and_effects(&mut func, table, Some(&env.interns), None, &mut w),
            "Case 2 must never hand off an outer indirect Deref across a loop header"
        );
    }

    // 3. Negative: double Case 2 hand-off (`obj1` hands off to `obj2`; escaping `obj3` MUST NOT
    //    also alias `obj1`!).
    {
        let mut b = builder(vec![env.ref_owned_item], env.owned_item_ty);
        let entry = FuncBuilder::ENTRY;
        let ptr = b.param(env.ref_owned_item, O);
        let obj1 = b.op(entry, OpKind::Deref(ptr), env.owned_item_ty, O);
        let _s1 = b.op(
            entry,
            OpKind::Field {
                base: obj1,
                variant: None,
                field: 1,
            },
            env.u32_ty,
            O,
        );
        let obj2 = b.op(entry, OpKind::Deref(ptr), env.owned_item_ty, O);
        let obj3 = b.op(entry, OpKind::Deref(ptr), env.owned_item_ty, O);
        let c7 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }),
            env.u32_ty,
            O,
        );
        b.effect(
            entry,
            OpKind::SetField {
                base: obj2,
                variant: None,
                field: 1,
                v: c7,
            },
            O,
        );
        b.terminate(entry, RTerm::Return(Some(obj3)));

        let mut func = b.finish();
        func.verify(table).expect("pre-GVN verifies");
        let mut w = Vec::new();
        assert!(run_with_interns_and_effects(
            &mut func,
            table,
            Some(&env.interns),
            None,
            &mut w,
        ));
        func.verify(table).expect("post-GVN verifies");
        let set_base = func.blocks[entry]
            .plain_ops
            .iter()
            .find_map(|op| match op.kind {
                OpKind::SetField { base, .. } => Some(base),
                _ => None,
            })
            .expect("SetField op");
        assert_eq!(set_base, obj1, "first escaping obj2 hands off to obj1");
        assert_eq!(
            func.blocks[entry].term,
            RTerm::Return(Some(obj3)),
            "second escaping obj3 must NOT also alias already-handed-off obj1"
        );
    }
}
