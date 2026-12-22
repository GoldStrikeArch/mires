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
fn duplicate_load_across_assert_and_branch_enables_range_bounds_elision() {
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
    assert!(dce::run_with(
        &mut func,
        &table,
        &dce::Options::default(),
        &mut witnesses.closed
    ));
    func.verify(&table).expect("post-DCE func verifies");

    let range_stats = range::run(&mut func, &table, &mut witnesses);
    assert_eq!(range_stats.asserts_removed, 1);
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
    assert_eq!(stats.asserts_removed, 1);
    assert_eq!(stats.witnesses_failed, 0);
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
    assert!(!run(&mut func, &table, None));
    func.verify(&table)
        .expect("post-GVN still verifies without UseAfterMove");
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
