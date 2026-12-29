#![allow(
    clippy::too_many_lines,
    reason = "unit tests build multi-block JIR fixtures inline"
)]

use super::cleanup::compact_values;
use super::*;
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{
    BlockTarget, CallLikeThrowingOpKind, FuncBuilder, InvokeOp, Proj, RBlockId, RCallee, RTerm,
    Root, SwitchCase, ThrowingOpKind,
};
use crate::jir::semantic::{
    AbiSignature, BinaryOp, CallSemantic, CastKind, DefinitionId, InlineHint, ItemId, Signature,
    TypeId,
};
use crate::jir::types::{
    EnumBoundaryKind, EnumMeta, FieldIdx, HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape,
    LayoutFacts, NominalAbi, PinnedBoundary, StructCandidate, StructMeta, TypeDescriptor, TypeKind,
    VariantIdx,
};
use crate::jir::{OriginId, StrId};
use mires_object::index_vec::IndexVec;

fn split_payload_merges(func: &mut Func, table: &TypeTable) -> bool {
    FuncMut::track(func, |fm| {
        super::jump_thread::split_payload_merges(
            fm,
            table,
            &mut CfgCache::new(),
            &mut RoundCache::new(),
        )
    })
    .0
}

fn fold_signed_lt_step_overflow(func: &mut Func, table: &TypeTable) -> bool {
    FuncMut::track(func, |fm| {
        super::checked_arith::fold_signed_lt_step_overflow(fm, table, &mut CfgCache::new())
    })
    .0
}

fn thread_one_merge(
    func: &mut Func,
    table: &TypeTable,
    witnesses: &mut Vec<ClosedWitness>,
) -> bool {
    FuncMut::track(func, |fm| {
        super::jump_thread::thread_one_merge(
            fm,
            table,
            witnesses,
            &mut CfgCache::new(),
            &mut RoundCache::new(),
        )
    })
    .0
}

const I32: TypeId = TypeId(1);
const NO_ORIGIN: OriginId = OriginId(0);

/// A table with one type: `i32`, which is what every value below is.
fn table() -> TypeTable {
    let mut table = TypeTable::new();
    table.insert(TypeDescriptor {
        id: I32,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: LayoutFacts::unknown(true),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: true,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(I32)
        },
    });
    table
}

fn builder() -> FuncBuilder {
    FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 0,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 0,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: Vec::new(),
            result: I32,
        },
    )
}

fn constant(value: u128) -> OpKind {
    OpKind::Const(ConstTree::Scalar {
        bits: value,
        width: IntWidth::W32,
    })
}

/// A projected unsigned checked add stays entirely scalar.
#[test]
fn unsigned_checked_add_pair_is_split_before_lowering() {
    use crate::jir::types::{FieldDescriptor, FieldKey};

    const U32: TypeId = TypeId(3);
    const BOOL: TypeId = TypeId(4);
    const CHECKED: TypeId = TypeId(5);

    let scalar = |id, kind, int: Option<IntFacts>| TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::unknown(true),
        js: JsFacts {
            shape: int.map_or(JsShape::Plain, JsShape::Int),
            ..JsFacts::plain(id)
        },
    };
    let mut types = TypeTable::new();
    types.insert(scalar(
        U32,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        Some(IntFacts {
            signed: false,
            width: IntWidth::W32,
        }),
    ));
    types.insert(scalar(BOOL, TypeKind::Bool, None));
    let mut checked = scalar(CHECKED, TypeKind::Tuple(vec![U32, BOOL]), None);
    checked.js.is_indirect = true;
    checked.js.needs_clone = true;
    checked.js.shape = JsShape::PositionalFields(IndexVec::from(vec![
        FieldDescriptor {
            key: FieldKey::Index(0),
            ty: U32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Index(1),
            ty: BOOL,
            offset: 4,
        },
    ]));
    types.insert(checked);

    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let lhs = b.param(U32, NO_ORIGIN);
    let rhs = b.param(U32, NO_ORIGIN);
    let pair = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::AddWithOverflow,
            l: lhs,
            r: rhs,
            ty: U32,
        },
        CHECKED,
        NO_ORIGIN,
    );
    let wrapped = b.op(
        entry,
        OpKind::Field {
            base: pair,
            variant: None,
            field: 0,
        },
        U32,
        NO_ORIGIN,
    );
    let overflow = b.op(
        entry,
        OpKind::Field {
            base: pair,
            variant: None,
            field: 1,
        },
        BOOL,
        NO_ORIGIN,
    );
    let output = b.op(
        entry,
        OpKind::Aggregate {
            ty: CHECKED,
            variant: 0,
            active_field: None,
            fields: vec![wrapped, overflow],
        },
        CHECKED,
        NO_ORIGIN,
    );
    b.terminate(entry, RTerm::Return(Some(output)));
    let mut func = b.finish();
    func.sig.abi.parameters = 2;
    func.sig.arguments = vec![U32, U32];
    func.sig.result = CHECKED;
    let mut witnesses = Vec::new();

    assert!(run_with(
        &mut func,
        &types,
        &Options::default(),
        &mut witnesses
    ));
    func.verify(&types).expect("split checked add verifies");
    assert!(!func.blocks[RBlockId(0)].all_ops().any(|op| matches!(
        op.kind,
        OpKind::Binary {
            op: BinaryOp::AddWithOverflow,
            ..
        } | OpKind::Field { .. }
    )));
    assert!(func.blocks[RBlockId(0)].all_ops().any(|op| matches!(
        op.kind,
        OpKind::Binary {
            op: BinaryOp::Lt,
            ..
        }
    )));
    super::super::witness::check_closed(&witnesses, &types).expect("split witness checks");
}

/// A `switch` on a constant takes one edge, and the arms it did not take go away with the
/// blocks that held them.
#[test]
fn a_constant_switch_folds_and_its_dead_arm_goes() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let scrut = b.op(entry, constant(1), I32, NO_ORIGIN);
    let taken = b.block();
    let dead = b.block();
    b.terminate(
        entry,
        RTerm::Switch {
            scrut,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(1, taken)],
            default: BlockTarget::bare(dead),
        },
    );
    let one = b.op(taken, constant(7), I32, NO_ORIGIN);
    b.terminate(taken, RTerm::Return(Some(one)));
    b.terminate(dead, RTerm::Unreachable);
    let mut func = b.finish();

    assert!(run(&mut func, &table()));
    assert_eq!(func.blocks.len(), 2, "the default arm is unreachable");
    assert!(matches!(
        func.blocks[RBlockId(0)].term,
        RTerm::Goto(ref t) if t.block == RBlockId(1)
    ));
}

/// An assert whose constant condition equals `expected` can never fire and goes; one whose
/// constant disagrees always fires and stays, and one on a non-constant is never touched.
#[test]
fn settled_asserts_go_and_live_ones_stay() {
    use crate::jir::repr::RAssertMessage;
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let truth = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W8,
        }),
        I32,
        NO_ORIGIN,
    );
    let falsity = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W8,
        }),
        I32,
        NO_ORIGIN,
    );
    // A function parameter is not constant, so the pass has no verdict on it.
    let unknown = b.param(I32, NO_ORIGIN);
    let assert = |cond, expected| OpKind::Assert {
        cond,
        expected,
        msg: RAssertMessage::NullPointer,
        track_caller: CallerLocation::None,
    };
    b.effect(entry, assert(truth, true), NO_ORIGIN); // settled: goes
    b.effect(entry, assert(falsity, false), NO_ORIGIN); // settled: goes
    b.effect(entry, assert(truth, false), NO_ORIGIN); // always fires: stays
    b.effect(entry, assert(unknown, true), NO_ORIGIN); // not constant: stays
    let zero = b.op(entry, constant(0), I32, NO_ORIGIN);
    b.terminate(entry, RTerm::Return(Some(zero)));
    let mut func = b.finish();

    assert!(run(&mut func, &table()));
    let kept: Vec<bool> = func.blocks[RBlockId(0)]
        .all_ops()
        .filter_map(|op| match &op.kind {
            OpKind::Assert { expected, .. } => Some(*expected),
            _ => None,
        })
        .collect();
    assert_eq!(
        kept,
        vec![false, true],
        "the always-firing and the non-constant assert survive"
    );
}

/// An unused pure op goes; an effectful one stays however unused its result is.
#[test]
fn dead_pure_ops_go_and_effects_stay() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let unused = b.op(entry, constant(1), I32, NO_ORIGIN);
    // A chain: `dead` reads `unused`, and nothing reads `dead`. Both go, in one call.
    let _dead = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: unused,
            r: unused,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    let _call = b.op(
        entry,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                link_name: StrId(0),
            },
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        NO_ORIGIN,
    );
    let kept = b.op(entry, constant(3), I32, NO_ORIGIN);
    b.terminate(entry, RTerm::Return(Some(kept)));
    let mut func = b.finish();

    assert!(run(&mut func, &table()));
    assert_eq!(
        func.blocks[RBlockId(0)].plain_ops.len(),
        2,
        "the call and the return value"
    );
    assert!(matches!(
        func.blocks[RBlockId(0)].plain_ops[0].kind,
        OpKind::Call { .. }
    ));
}

/// A loop-carried parameter whose only other incoming value is one constant is trivial: the
/// self reference on the back edge does not count against it.
#[test]
fn a_loop_invariant_parameter_is_replaced_by_its_one_value() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let seed = b.op(entry, constant(5), I32, NO_ORIGIN);
    let header = b.block();
    let param = b.block_param(header, I32, NO_ORIGIN);
    let exit = b.block();
    b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![seed])));
    // `header` loops back to itself passing the parameter, or leaves with it.
    b.terminate(
        header,
        RTerm::Switch {
            scrut: param,
            scrut_ty: I32,
            cases: vec![SwitchCase::new(0, BlockTarget::new(header, vec![param]))],
            default: BlockTarget::bare(exit),
        },
    );
    b.terminate(exit, RTerm::Return(Some(param)));
    let mut func = b.finish();

    assert!(run(&mut func, &table()));
    assert!(
        func.blocks[RBlockId(1)].params.is_empty(),
        "the parameter is trivial"
    );
    assert!(matches!(
        func.blocks[RBlockId(0)].term,
        RTerm::Goto(ref t) if t.args.is_empty()
    ));
    assert!(matches!(
        func.blocks[RBlockId(2)].term,
        RTerm::Return(Some(v)) if v == seed
    ));
}

/// Substituting a trivial parameter whose sole incoming value is moved along a loop or sibling path
/// (or whose parameter itself is moved) would introduce a `UseAfterMove`; `remove_trivial_params`
/// must keep the parameter intact so JIR verification stays sound.
#[test]
fn a_moved_trivial_param_or_incoming_value_is_not_substituted() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let seed = b.param(I32, NO_ORIGIN);
    let flag = b.param(I32, NO_ORIGIN);
    let join = b.block();
    let param = b.block_param(join, I32, NO_ORIGIN);
    let mover = b.block();
    let exit = b.block();
    let exit_moved = b.block();
    b.terminate(entry, RTerm::Goto(BlockTarget::new(join, vec![seed])));
    b.terminate(
        join,
        RTerm::Switch {
            scrut: flag,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(mover),
        },
    );
    // Moving `seed` in `mover` is live (observed via `exit_moved`) and valid because `exit` uses
    // `param`, not `seed`.
    let moved = b.op(mover, OpKind::Move(seed), I32, NO_ORIGIN);
    b.terminate(
        mover,
        RTerm::Switch {
            scrut: moved,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(exit_moved),
        },
    );
    b.terminate(exit, RTerm::Return(Some(param)));
    b.terminate(exit_moved, RTerm::Return(Some(moved)));
    let mut func = b.finish();
    func.sig.abi.parameters = func.params().len() as u16;
    func.verify(&table()).expect("initial IR must verify");

    run(&mut func, &table());
    func.verify(&table())
        .expect("DCE must not introduce UseAfterMove on moved incoming value");
    assert_eq!(
        func.blocks[RBlockId(1)].params.len(),
        1,
        "trivial param backed by a moved incoming value must remain"
    );
}

/// A used trivial parameter and an unused neighbor are removed in one stable positional edit.
#[test]
fn a_dead_parameter_and_a_trivial_neighbor_drop_together() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let kept = b.op(entry, constant(5), I32, NO_ORIGIN);
    let unused = b.op(entry, constant(9), I32, NO_ORIGIN);
    let join = b.block();
    let kept_param = b.block_param(join, I32, NO_ORIGIN);
    let _dead_param = b.block_param(join, I32, NO_ORIGIN);
    b.terminate(
        entry,
        RTerm::Goto(BlockTarget::new(join, vec![kept, unused])),
    );
    b.terminate(join, RTerm::Return(Some(kept_param)));
    let mut func = b.finish();

    assert!(run(&mut func, &table()));
    assert!(func.blocks[RBlockId(1)].params.is_empty());
    assert!(matches!(
        func.blocks[RBlockId(0)].term,
        RTerm::Goto(ref t) if t.args.is_empty()
    ));
    assert!(matches!(
        func.blocks[RBlockId(1)].term,
        RTerm::Return(Some(value)) if value == kept
    ));
    func.verify(&table()).unwrap();
}

/// `assert!(0 < size && size <= isize::MAX)` becomes two literal comparisons after
/// monomorphization; folding them removes the unreachable panic arm and its dead `panic`
/// reference.
#[test]
fn a_literal_comparison_folds_and_takes_the_panic_arm_with_it() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let zero = b.op(entry, constant(0), I32, NO_ORIGIN);
    let four = b.op(entry, constant(4), I32, NO_ORIGIN);
    let less = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: zero,
            r: four,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    let ok = b.block();
    let panics = b.block();
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: less,
            scrut_ty: I32,
            // `0` is the false arm; a `bool` switch's default is the true one.
            cases: vec![SwitchCase::bare(0, panics)],
            default: BlockTarget::bare(ok),
        },
    );
    let result = b.op(ok, constant(7), I32, NO_ORIGIN);
    b.terminate(ok, RTerm::Return(Some(result)));
    b.terminate(panics, RTerm::Unreachable);
    let mut func = b.finish();

    assert!(run(&mut func, &table()));
    assert_eq!(func.blocks.len(), 2, "the panic arm is unreachable");
    // A signed comparison reads its operands sign-extended: `-1 < 4`, not `0xffff_ffff < 4`.
    assert!(signed_value(u128::from(u32::MAX), 32) < 0);
}

/// `FuncBuilder::finish` with the JavaScript parameter count synced to the parameters the
/// test actually added, which `Func::verify` checks.
fn finished(b: FuncBuilder) -> Func {
    let mut func = b.finish();
    func.sig.abi.parameters = func.params().len() as u16;
    func
}

const OPTION: TypeId = TypeId(2);

/// The [`table`] plus an `Option`-shaped tagged enum: variant 0 carries nothing at
/// discriminant 0, variant 1 carries one `i32` at discriminant 1.
fn option_table() -> TypeTable {
    use crate::jir::types::{FieldDescriptor, FieldKey, VariantDescriptor};
    let mut table = table();
    table.insert(TypeDescriptor {
        id: OPTION,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 7,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: StrId(0),
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: StrId(0),
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: I32,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::unknown(true),
        js: JsFacts {
            is_indirect: true,
            shape: JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(OPTION)
        },
    });
    table
}

/// The merge-then-switch shape: an option built as `Some` on one edge and `None` on the
/// other, discriminated immediately at the merge. Returns the builder plus the ids of the
/// creation blocks and the option values, with the merge at the returned block id.
fn merge_shape(b: &mut FuncBuilder) -> (RBlockId, RBlockId, ValueId, ValueId, RBlockId) {
    let entry = FuncBuilder::ENTRY;
    let scrut = b.param(I32, NO_ORIGIN);
    let some_bb = b.block();
    let none_bb = b.block();
    let merge = b.block();
    let param = b.block_param(merge, OPTION, NO_ORIGIN);
    let some_arm = b.block();
    let arm_param = b.block_param(some_arm, OPTION, NO_ORIGIN);
    let none_arm = b.block();
    b.terminate(
        entry,
        RTerm::Switch {
            scrut,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, none_bb)],
            default: BlockTarget::bare(some_bb),
        },
    );
    let payload = b.op(some_bb, constant(7), I32, NO_ORIGIN);
    let some_value = b.op(
        some_bb,
        OpKind::Aggregate {
            ty: OPTION,
            variant: 1,
            active_field: None,
            fields: vec![payload],
        },
        OPTION,
        NO_ORIGIN,
    );
    b.terminate(
        some_bb,
        RTerm::Goto(BlockTarget::new(merge, vec![some_value])),
    );
    let none_value = b.op(
        none_bb,
        OpKind::Aggregate {
            ty: OPTION,
            variant: 0,
            active_field: None,
            fields: Vec::new(),
        },
        OPTION,
        NO_ORIGIN,
    );
    b.terminate(
        none_bb,
        RTerm::Goto(BlockTarget::new(merge, vec![none_value])),
    );
    let discr = b.op(merge, OpKind::Discriminant(param), I32, NO_ORIGIN);
    b.terminate(
        merge,
        RTerm::Switch {
            scrut: discr,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, none_arm)],
            default: BlockTarget::new(some_arm, vec![param]),
        },
    );
    let field = b.op(
        some_arm,
        OpKind::Field {
            base: arm_param,
            variant: Some(1),
            field: 0,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(some_arm, RTerm::Return(Some(field)));
    let fallback = b.op(none_arm, constant(9), I32, NO_ORIGIN);
    b.terminate(none_arm, RTerm::Return(Some(fallback)));
    (some_bb, none_bb, some_value, none_value, merge)
}

/// How many `Discriminant` ops the function still holds.
fn discriminants(func: &Func) -> usize {
    func.blocks
        .iter()
        .flat_map(|block| block.all_ops())
        .filter(|op| matches!(op.kind, OpKind::Discriminant(_)))
        .count()
}

/// Both creation edges of a merge-then-switch jump straight to their arms, the merge dies,
/// and the function still verifies.
#[test]
fn a_variant_merge_is_threaded_per_edge() {
    let mut b = builder();
    merge_shape(&mut b);
    let mut func = finished(b);
    let table = option_table();

    assert!(run(&mut func, &table));
    assert_eq!(discriminants(&func), 0, "the merge block is gone");
    func.verify(&table).expect("threaded function verifies");
    // The `Some` path returns the payload's constant, the `None` path the fallback: both
    // arms are reached directly now, so both return constants survive.
    let returned: Vec<ValueId> = func
        .blocks
        .iter()
        .filter_map(|block| match block.term {
            RTerm::Return(Some(v)) => Some(v),
            _ => None,
        })
        .collect();
    assert_eq!(returned.len(), 2, "both arms stay reachable");
}

#[test]
fn threading_preserves_the_private_normal_successor() {
    let mut b = builder();
    let (some, other, some_value, other_value, normal) = merge_shape(&mut b);
    let cleanup = b.block();
    let payload = b.op(other, constant(9), I32, NO_ORIGIN);
    b.invoke_effect(
        some,
        ThrowingOpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                link_name: StrId(0),
            },
            args: vec![],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        NO_ORIGIN,
        BlockTarget::new(normal, vec![some_value]),
        BlockTarget::bare(cleanup),
    );
    b.terminate(cleanup, RTerm::Throw(None));
    let mut func = finished(b);
    let RTerm::Switch {
        default: BlockTarget { block: shared, .. },
        ..
    } = func.blocks[normal].term
    else {
        unreachable!()
    };
    let other = &mut func.blocks[other];
    other.plain_ops.rotate_right(1);
    let OpKind::Aggregate {
        variant, fields, ..
    } = &mut other.plain_ops[1].kind
    else {
        unreachable!()
    };
    *variant = 1;
    *fields = vec![payload];
    other.term = RTerm::Goto(BlockTarget::new(shared, vec![other_value]));
    let table = option_table();
    func.verify(&table).unwrap();
    assert!(!thread_one_merge(&mut func, &table, &mut vec![]));
    run(&mut func, &table);
    func.verify(&table).unwrap();
}

/// A value whose storage escapes its ssa name (here through `SetDiscriminant`) is never
/// threaded on, while the other edge still is.
#[test]
fn an_escaping_discriminant_is_not_threaded() {
    let mut b = builder();
    let (some_bb, _, some_value, _, _) = merge_shape(&mut b);
    b.effect(
        some_bb,
        OpKind::SetDiscriminant {
            base: some_value,
            variant: 1,
        },
        NO_ORIGIN,
    );
    let mut func = finished(b);
    let table = option_table();

    run(&mut func, &table);
    assert_eq!(
        discriminants(&func),
        1,
        "the merge survives for the pinned edge"
    );
    func.verify(&table).expect("still verifies");
}

/// A merge block with any op besides the one `Discriminant` is refused whole: retargeting
/// would skip that op, and duplicating it is not this rule's business.
#[test]
fn a_merge_with_extra_work_is_not_threaded() {
    let mut b = builder();
    let (_, _, _, _, merge) = merge_shape(&mut b);
    // An extra op in the merge, kept alive by an arm's return below.
    let extra = b.op(merge, constant(5), I32, NO_ORIGIN);
    // Reroute the none arm to return the merge-defined value so nothing deletes it.
    let none_arm = RBlockId(func_none_arm(&b));
    b.terminate(none_arm, RTerm::Return(Some(extra)));
    let mut func = finished(b);
    let table = option_table();

    run(&mut func, &table);
    assert_eq!(discriminants(&func), 1, "the merge is untouched");
    func.verify(&table).expect("still verifies");
}

/// The none arm's block id in the [`merge_shape`] layout.
fn func_none_arm(b: &FuncBuilder) -> u32 {
    (b.func().blocks.len() - 1) as u32
}

/// An arm edge that wants a value the merge defines (the discriminant itself) refuses the
/// thread for that edge.
#[test]
fn an_arm_wanting_the_discriminant_is_not_threaded() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let scrut = b.param(I32, NO_ORIGIN);
    let some_bb = b.block();
    let merge = b.block();
    let param = b.block_param(merge, OPTION, NO_ORIGIN);
    let arm = b.block();
    let arm_param = b.block_param(arm, I32, NO_ORIGIN);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, some_bb)],
            default: BlockTarget::bare(some_bb),
        },
    );
    let some_value = b.op(
        some_bb,
        OpKind::Aggregate {
            ty: OPTION,
            variant: 1,
            active_field: None,
            fields: Vec::new(),
        },
        OPTION,
        NO_ORIGIN,
    );
    b.terminate(
        some_bb,
        RTerm::Goto(BlockTarget::new(merge, vec![some_value])),
    );
    let discr = b.op(merge, OpKind::Discriminant(param), I32, NO_ORIGIN);
    b.terminate(
        merge,
        RTerm::Switch {
            scrut: discr,
            scrut_ty: I32,
            cases: Vec::new(),
            default: BlockTarget::new(arm, vec![discr]),
        },
    );
    b.terminate(arm, RTerm::Return(Some(arm_param)));
    let mut func = finished(b);
    let table = option_table();

    run(&mut func, &table);
    assert_eq!(discriminants(&func), 1, "the edge is refused");
    func.verify(&table).expect("still verifies");
}

/// Two edges passing the same constant value through two different `Const` ops fold like a
/// single value: the parameter goes and a constant at the block's head stands in.
#[test]
fn a_parameter_fed_one_constant_value_twice_folds() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let scrut = b.param(I32, NO_ORIGIN);
    let left = b.block();
    let right = b.block();
    let join = b.block();
    let param = b.block_param(join, I32, NO_ORIGIN);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, left)],
            default: BlockTarget::bare(right),
        },
    );
    let a = b.op(left, constant(7), I32, NO_ORIGIN);
    b.terminate(left, RTerm::Goto(BlockTarget::new(join, vec![a])));
    let c = b.op(right, constant(7), I32, NO_ORIGIN);
    b.terminate(right, RTerm::Goto(BlockTarget::new(join, vec![c])));
    b.terminate(join, RTerm::Return(Some(param)));
    let mut func = finished(b);

    assert!(run(&mut func, &table()));
    let join_block = func
        .blocks
        .iter()
        .find(|b| matches!(b.term, RTerm::Return(_)))
        .expect("return block");
    assert!(join_block.params.is_empty(), "the parameter folded");
    assert!(
        !func
            .blocks
            .iter()
            .any(|b| matches!(b.term, RTerm::Switch { .. })),
        "dead empty diamond switch collapses once both arms fold to the same constant"
    );
    assert!(
        matches!(join_block.term, RTerm::Return(Some(v))
        if matches!(
            func.blocks.iter().flat_map(|b| b.all_ops()).find(|op| op.result == Some(v)),
            Some(op) if matches!(op.kind, OpKind::Const(_))
        )),
        "the return reads a constant"
    );
    func.verify(&table()).expect("still verifies");
}

/// Two different constant values do not fold, exactly as two different values never did.
#[test]
fn different_constant_values_do_not_fold() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let scrut = b.param(I32, NO_ORIGIN);
    let left = b.block();
    let right = b.block();
    let join = b.block();
    let param = b.block_param(join, I32, NO_ORIGIN);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, left)],
            default: BlockTarget::bare(right),
        },
    );
    let a = b.op(left, constant(7), I32, NO_ORIGIN);
    b.terminate(left, RTerm::Goto(BlockTarget::new(join, vec![a])));
    let c = b.op(right, constant(8), I32, NO_ORIGIN);
    b.terminate(right, RTerm::Goto(BlockTarget::new(join, vec![c])));
    b.terminate(join, RTerm::Return(Some(param)));
    let mut func = finished(b);

    assert!(!run(&mut func, &table()), "nothing here folds");
    assert_eq!(func.blocks[RBlockId(3)].params.len(), 1);
}

/// A dead call goes only when the oracle vouches for its callee, and stays without one.
#[test]
fn a_dead_call_needs_the_purity_oracle() {
    let call = || OpKind::Call {
        callee: RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            link_name: StrId(0),
        },
        args: Vec::new(),
        track_caller: CallerLocation::None,
        semantic: CallSemantic::Ordinary,
    };
    let build = || {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let _dead = b.op(entry, call(), I32, NO_ORIGIN);
        let kept = b.op(entry, constant(3), I32, NO_ORIGIN);
        b.terminate(entry, RTerm::Return(Some(kept)));
        b.finish()
    };

    let mut without = build();
    run(&mut without, &table());
    assert_eq!(
        without.blocks[RBlockId(0)].plain_ops.len(),
        2,
        "no oracle, the call stays"
    );

    let mut with = build();
    let oracle = |_: &RCallee| true;
    let options = Options {
        pure_call: Some(&oracle),
        ..Options::default()
    };
    assert!(run_with(&mut with, &table(), &options, &mut Vec::new()));
    assert_eq!(
        with.blocks[RBlockId(0)].plain_ops.len(),
        1,
        "the oracle deletes the call"
    );
    assert!(matches!(
        with.blocks[RBlockId(0)].plain_ops[0].kind,
        OpKind::Const(_)
    ));
}

#[test]
fn a_dead_protected_call_keeps_its_exception_boundary() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let normal = b.block();
    let cleanup = b.block();
    let kept = b.op(entry, constant(3), I32, NO_ORIGIN);
    b.op(entry, constant(9), I32, NO_ORIGIN);
    b.invoke_op(
        entry,
        CallLikeThrowingOpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                link_name: StrId(0),
            },
            args: vec![],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        NO_ORIGIN,
        BlockTarget::bare(normal),
        BlockTarget::bare(cleanup),
    );
    b.terminate(normal, RTerm::Return(Some(kept)));
    b.terminate(cleanup, RTerm::Throw(None));
    let mut func = b.finish();
    func.verify(&table()).unwrap();
    let oracle = |_: &RCallee| true;
    let options = Options {
        pure_call: Some(&oracle),
        ..Options::default()
    };
    assert!(run_with(&mut func, &table(), &options, &mut vec![]));
    func.verify(&table()).unwrap();
    assert_eq!(func.blocks[RBlockId(0)].op_count(), 2);
    assert!(matches!(
        func.blocks[RBlockId(0)].invoke_op().unwrap().kind,
        OpKind::Call { .. }
    ));
    assert!(matches!(
        func.blocks[RBlockId(0)].term,
        RTerm::Invoke { .. }
    ));
}

/// An intercepted call — a host-semantic callee here — is never the oracle's to vouch
/// dead, purity notwithstanding: the summary describes the Rust body, and the lowering
/// replaces that body with observable template/effect emission.
#[test]
fn the_pure_call_oracle_never_vouches_an_intercepted_call() {
    let call = || OpKind::Call {
        callee: RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            link_name: StrId(0),
        },
        args: Vec::new(),
        track_caller: CallerLocation::None,
        semantic: CallSemantic::Host(crate::jir::semantic::HostPayload::Block(
            mires_object::jir::interns::BytesId(0),
        )),
    };
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let _dead = b.op(entry, call(), I32, NO_ORIGIN);
    let kept = b.op(entry, constant(3), I32, NO_ORIGIN);
    b.terminate(entry, RTerm::Return(Some(kept)));
    let mut func = b.finish();

    let oracle = |_: &RCallee| true;
    let options = Options {
        pure_call: Some(&oracle),
        ..Options::default()
    };
    run_with(&mut func, &table(), &options, &mut Vec::new());
    assert_eq!(
        func.blocks[RBlockId(0)].plain_ops.len(),
        2,
        "the intercepted call stays, oracle or no oracle"
    );
}

/// Every fold records a witness, the witnesses check against the final function, and a
/// corrupted one is rejected.
#[test]
fn folds_record_checkable_witnesses() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let zero = b.op(entry, constant(0), I32, NO_ORIGIN);
    let four = b.op(entry, constant(4), I32, NO_ORIGIN);
    let less = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: zero,
            r: four,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    let ok = b.block();
    let panics = b.block();
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: less,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, panics)],
            default: BlockTarget::bare(ok),
        },
    );
    let result = b.op(ok, constant(7), I32, NO_ORIGIN);
    b.terminate(ok, RTerm::Return(Some(result)));
    b.terminate(panics, RTerm::Unreachable);
    let mut func = b.finish();
    let table = table();
    let mut witnesses = Vec::new();

    assert!(run_with(
        &mut func,
        &table,
        &Options::default(),
        &mut witnesses
    ));
    assert!(
        witnesses
            .iter()
            .any(|w| matches!(w, super::super::witness::ClosedWitness::ConstFold { .. })),
        "the comparison fold is witnessed"
    );
    assert!(
        witnesses
            .iter()
            .any(|w| matches!(w, super::super::witness::ClosedWitness::BranchFold { .. })),
        "the switch fold is witnessed"
    );
    super::super::witness::check_closed(&witnesses, &table).expect("witnesses check");

    // Corrupt the fold's recorded result: the independent evaluator disagrees.
    for witness in &mut witnesses {
        if let super::super::witness::ClosedWitness::ConstFold { result, .. } = witness {
            *result = !*result;
        }
    }
    assert!(super::super::witness::check_closed(&witnesses, &table).is_err());
}

/// A parameter that genuinely merges two values stays, and so does its edge argument. The
/// switch is on a function parameter, so nothing folds it.
#[test]
fn a_real_merge_parameter_stays() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let scrut = b.param(I32, NO_ORIGIN);
    let left = b.block();
    let right = b.block();
    let join = b.block();
    let param = b.block_param(join, I32, NO_ORIGIN);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, left)],
            default: BlockTarget::bare(right),
        },
    );
    let a = b.op(left, constant(1), I32, NO_ORIGIN);
    b.terminate(left, RTerm::Goto(BlockTarget::new(join, vec![a])));
    let c = b.op(right, constant(2), I32, NO_ORIGIN);
    b.terminate(right, RTerm::Goto(BlockTarget::new(join, vec![c])));
    b.terminate(join, RTerm::Return(Some(param)));
    let mut func = b.finish();

    assert!(!run(&mut func, &table()), "nothing here is dead");
    assert_eq!(func.blocks.len(), 4);
    assert_eq!(func.blocks[RBlockId(3)].params, vec![param]);
    assert!(matches!(
        func.blocks[RBlockId(3)].term,
        RTerm::Return(Some(v)) if v == param
    ));
}

/// A merge parameter read only as the `Some` payload is split per edge: the creation edge
/// passes the payload straight from its `Aggregate`, the switch-proven opaque edge reads it
/// in a block of its own, and no option value crosses the merge any more.
#[test]
fn a_payload_only_merge_is_split_per_edge() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let selector = b.param(I32, NO_ORIGIN);
    // A caller-supplied option: a real value no escape analysis can virtualize, which is
    // exactly the `nth`-call shape the rule exists for.
    let opaque = b.param(OPTION, NO_ORIGIN);
    let agg_bb = b.block();
    let switch_bb = b.block();
    let merge = b.block();
    let param = b.block_param(merge, OPTION, NO_ORIGIN);
    let none_arm = b.block();
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: selector,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, agg_bb)],
            default: BlockTarget::bare(switch_bb),
        },
    );
    let payload = b.op(agg_bb, constant(7), I32, NO_ORIGIN);
    let some_value = b.op(
        agg_bb,
        OpKind::Aggregate {
            ty: OPTION,
            variant: 1,
            active_field: None,
            fields: vec![payload],
        },
        OPTION,
        NO_ORIGIN,
    );
    b.terminate(
        agg_bb,
        RTerm::Goto(BlockTarget::new(merge, vec![some_value])),
    );
    let discr = b.op(switch_bb, OpKind::Discriminant(opaque), I32, NO_ORIGIN);
    b.terminate(
        switch_bb,
        RTerm::Switch {
            scrut: discr,
            scrut_ty: I32,
            cases: vec![SwitchCase::new(1, BlockTarget::new(merge, vec![opaque]))],
            default: BlockTarget::bare(none_arm),
        },
    );
    let field = b.op(
        merge,
        OpKind::Field {
            base: param,
            variant: Some(1),
            field: 0,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(merge, RTerm::Return(Some(field)));
    let fallback = b.op(none_arm, constant(9), I32, NO_ORIGIN);
    b.terminate(none_arm, RTerm::Return(Some(fallback)));
    let mut func = finished(b);
    let table = option_table();

    assert!(split_payload_merges(&mut func, &table), "the rule fires");
    // The merge takes the payload now: its parameter is the old projection result, and no
    // edge passes an option-typed value into it any more. (The ids are read before
    // `compact_values` renumbers them, exactly like the pipeline's witness checks.)
    let (merge_id, merge) = func
        .blocks
        .iter_enumerated()
        .find(|(_, block)| block.params.contains(&field))
        .expect("the projection result became a parameter");
    assert!(matches!(merge.term, RTerm::Return(Some(v)) if v == field));
    for block in &func.blocks {
        for (target, args) in block.term.edges() {
            if target == merge_id {
                assert!(
                    !args.contains(&some_value) && !args.contains(&opaque),
                    "no option crosses the merge"
                );
            }
        }
    }
    // The opaque edge got its own block: a `Field` of the opaque value, then the jump.
    assert!(
        func.blocks.iter().any(|block| {
            block
                .all_ops()
                .any(|op| matches!(op.kind, OpKind::Field { base, .. } if base == opaque))
                && matches!(block.term, RTerm::Goto(ref t) if t.block == merge_id)
        }),
        "the switch-proven edge reads the payload in a split block"
    );
    compact_values(&mut func);
    func.verify(&table).expect("split function verifies");
}

/// A switch proves the opaque argument's variant, but not that another whole-value use left
/// the reachable storage unchanged. Such an argument must not be projected on a split edge.
#[test]
fn a_pinned_switch_value_is_not_split() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let selector = b.param(I32, NO_ORIGIN);
    let opaque = b.param(OPTION, NO_ORIGIN);
    let agg_bb = b.block();
    let switch_bb = b.block();
    let merge = b.block();
    let param = b.block_param(merge, OPTION, NO_ORIGIN);
    let none_arm = b.block();
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: selector,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, agg_bb)],
            default: BlockTarget::bare(switch_bb),
        },
    );
    let payload = b.op(agg_bb, constant(7), I32, NO_ORIGIN);
    let some_value = b.op(
        agg_bb,
        OpKind::Aggregate {
            ty: OPTION,
            variant: 1,
            active_field: None,
            fields: vec![payload],
        },
        OPTION,
        NO_ORIGIN,
    );
    b.terminate(
        agg_bb,
        RTerm::Goto(BlockTarget::new(merge, vec![some_value])),
    );
    b.effect(
        switch_bb,
        OpKind::Call {
            callee: RCallee::Nop,
            args: vec![opaque],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        NO_ORIGIN,
    );
    let discr = b.op(switch_bb, OpKind::Discriminant(opaque), I32, NO_ORIGIN);
    b.terminate(
        switch_bb,
        RTerm::Switch {
            scrut: discr,
            scrut_ty: I32,
            cases: vec![SwitchCase::new(1, BlockTarget::new(merge, vec![opaque]))],
            default: BlockTarget::bare(none_arm),
        },
    );
    let field = b.op(
        merge,
        OpKind::Field {
            base: param,
            variant: Some(1),
            field: 0,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(merge, RTerm::Return(Some(field)));
    let fallback = b.op(none_arm, constant(9), I32, NO_ORIGIN);
    b.terminate(none_arm, RTerm::Return(Some(fallback)));
    let mut func = finished(b);
    let table = option_table();

    assert!(
        !split_payload_merges(&mut func, &table),
        "the whole-value use pins the switch argument"
    );
    func.verify(&table).expect("untouched function verifies");
}

/// A merge parameter with any use besides same-variant `Field` projections — here its own
/// `Discriminant`, and an arm edge passing it on — is refused whole.
#[test]
fn a_discriminated_merge_is_not_split() {
    let mut b = builder();
    merge_shape(&mut b);
    let mut func = finished(b);
    let table = option_table();

    assert!(
        !split_payload_merges(&mut func, &table),
        "a discriminant use keeps the object whole"
    );
    func.verify(&table).expect("untouched function verifies");
}

#[test]
fn orphaned_value_defs_compact_even_when_no_deletions_is_set() {
    let mut b = builder();
    let arg = b.param(I32, NO_ORIGIN);
    let orphan = b.op(FuncBuilder::ENTRY, constant(7), I32, NO_ORIGIN);
    let _ = orphan;
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(arg)));
    let mut func = finished(b);
    // Simulate an upstream pass (such as `slice_iter`) removing an op/param while leaving its
    // `ValueDef` in `func.values` for witness checking.
    func.blocks[RBlockId(0)].plain_ops.clear();
    let table = option_table();

    let opts = Options {
        no_deletions: true,
        ..Options::default()
    };
    let mut witnesses = Vec::new();
    let changed = run_with(&mut func, &table, &opts, &mut witnesses);
    assert!(!changed);
    func.verify(&table)
        .expect("compacts orphaned ValueDefs even when no_deletions = true");
}

#[test]
fn single_use_borrow_view_trivial_param_eliminates_so_pea_scalarizes() {
    use crate::jir::repr::{OpKind, Root};
    use crate::jir::types::{FieldDescriptor, FieldKey};

    const PAIR: TypeId = TypeId(3);
    const MUT_REF_PAIR: TypeId = TypeId(4);
    let mut tbl = table();
    let fields = vec![
        FieldDescriptor {
            key: FieldKey::Index(0),
            ty: I32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Index(1),
            ty: I32,
            offset: 4,
        },
    ];
    tbl.insert(TypeDescriptor {
        id: PAIR,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 99,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::from(fields),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::unknown(true),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(PAIR)
        },
    });
    tbl.insert(TypeDescriptor {
        id: MUT_REF_PAIR,
        name: None,
        kind: TypeKind::Reference {
            pointee: PAIR,
            mutable: true,
        },
        layout: LayoutFacts::unknown(true),
        js: JsFacts::plain(MUT_REF_PAIR),
    });

    let mut b = builder();
    let callee_entry = b.block();
    let exit = b.block();
    let entry = FuncBuilder::ENTRY;

    let f0 = b.op(entry, constant(42), I32, NO_ORIGIN);
    let f1 = b.op(entry, constant(7), I32, NO_ORIGIN);
    let iter = b.op(
        entry,
        OpKind::Aggregate {
            ty: PAIR,
            variant: 0,
            active_field: None,
            fields: vec![f0, f1],
        },
        PAIR,
        NO_ORIGIN,
    );
    let view = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(iter),
            path: Vec::new(),
            mutable: true,
        },
        MUT_REF_PAIR,
        NO_ORIGIN,
    );
    b.terminate(
        entry,
        RTerm::Goto(BlockTarget::new(callee_entry, vec![view])),
    );

    let self_param = b.block_param(callee_entry, MUT_REF_PAIR, NO_ORIGIN);
    let deref_val = b.op(callee_entry, OpKind::Deref(self_param), PAIR, NO_ORIGIN);
    let read0 = b.op(
        callee_entry,
        OpKind::Field {
            base: deref_val,
            variant: None,
            field: 0,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(callee_entry, RTerm::Goto(BlockTarget::bare(exit)));
    let _ = (read0, exit);
    b.terminate(exit, RTerm::Return(Some(read0)));

    let mut func = finished(b);
    func.verify(&tbl).expect("pre-dce Func::verify");
    assert!(super::run(&mut func, &tbl));
    assert!(
        func.blocks[callee_entry].params.is_empty(),
        "single-use BorrowView trivial param should be eliminated"
    );
    func.verify(&tbl).expect("post-dce Func::verify");

    let pea = crate::opt::partial_escape::run(&mut func, &tbl);
    assert_eq!(
        pea.scalarized, 1,
        "iter should scalarize once view edge is removed"
    );
    assert_eq!(pea.escaped, 0);
    func.verify(&tbl).expect("post-pea Func::verify");
}

#[test]
fn unused_cell_alloc_is_eliminated() {
    use crate::jir::repr::{OpKind, Root};

    const REF_I32: TypeId = TypeId(3);
    let mut tbl = table();
    tbl.insert(TypeDescriptor {
        id: REF_I32,
        name: None,
        kind: TypeKind::Reference {
            pointee: I32,
            mutable: false,
        },
        layout: LayoutFacts::unknown(true),
        js: JsFacts::plain(REF_I32),
    });

    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let zero = b.op(entry, constant(0), I32, NO_ORIGIN);
    let cell = b.cell(I32, false, NO_ORIGIN);
    b.effect(entry, OpKind::CellAlloc(cell), NO_ORIGIN);
    let dead_view = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Cell(cell),
            path: Vec::new(),
            mutable: false,
        },
        REF_I32,
        NO_ORIGIN,
    );
    let _ = dead_view;
    b.terminate(entry, RTerm::Return(Some(zero)));

    let mut func = finished(b);
    func.verify(&tbl).expect("pre-dce Func::verify");
    assert!(super::run(&mut func, &tbl));
    assert!(
        !func.blocks[entry]
            .all_ops()
            .any(|op| matches!(op.kind, OpKind::CellAlloc(_))),
        "dead CellAlloc should be removed once dead BorrowView drops"
    );
    func.verify(&tbl).expect("post-dce Func::verify");
}

fn signed_and_checked_table() -> TypeTable {
    use crate::jir::types::{FieldDescriptor, FieldKey};

    const BOOL: TypeId = TypeId(2);
    const U32: TypeId = TypeId(3);
    const CHECKED_I32: TypeId = TypeId(4);
    const I64: TypeId = TypeId(5);
    const CHECKED_I64: TypeId = TypeId(6);
    const STRUCT: TypeId = TypeId(7);
    const CHECKED_U32: TypeId = TypeId(8);
    const FOUR_STRUCT: TypeId = TypeId(9);

    let mut tbl = table();
    let make = |id, kind, int: Option<IntFacts>| TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::unknown(true),
        js: JsFacts {
            shape: int.map_or(JsShape::Plain, JsShape::Int),
            ..JsFacts::plain(id)
        },
    };
    tbl.insert(make(BOOL, TypeKind::Bool, None));
    tbl.insert(make(
        U32,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        Some(IntFacts {
            signed: false,
            width: IntWidth::W32,
        }),
    ));
    tbl.insert(make(
        I64,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W64,
        },
        Some(IntFacts {
            signed: true,
            width: IntWidth::W64,
        }),
    ));
    for (pair_id, elem_ty, elem_bytes) in [
        (CHECKED_I32, I32, 4u64),
        (CHECKED_U32, U32, 4u64),
        (CHECKED_I64, I64, 8u64),
    ] {
        let mut d = make(pair_id, TypeKind::Tuple(vec![elem_ty, BOOL]), None);
        d.js.is_indirect = true;
        d.js.needs_clone = true;
        d.js.shape = JsShape::PositionalFields(IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Index(0),
                ty: elem_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Index(1),
                ty: BOOL,
                offset: elem_bytes,
            },
        ]));
        tbl.insert(d);
    }
    let mut st = make(STRUCT, TypeKind::Tuple(vec![I32]), None);
    st.js.is_indirect = true;
    st.js.needs_clone = true;
    st.js.shape = JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
        key: FieldKey::Index(0),
        ty: I32,
        offset: 0,
    }]));
    tbl.insert(st);
    let mut four = make(
        FOUR_STRUCT,
        TypeKind::Tuple(vec![STRUCT, STRUCT, STRUCT, STRUCT]),
        None,
    );
    four.js.is_indirect = true;
    four.js.needs_clone = true;
    four.js.shape = JsShape::PositionalFields(
        (0..4)
            .map(|i| FieldDescriptor {
                key: FieldKey::Index(i),
                ty: STRUCT,
                offset: u64::from(i) * 4,
            })
            .collect(),
    );
    tbl.insert(four);
    tbl
}

#[test]
fn signed_lt_step_overflow_folds_i32_and_i64_and_rejects_unsafe_shapes() {
    use crate::jir::repr::RAssertMessage;

    const BOOL: TypeId = TypeId(2);
    const U32: TypeId = TypeId(3);
    const CHECKED_I32: TypeId = TypeId(4);
    const I64: TypeId = TypeId(5);
    const CHECKED_I64: TypeId = TypeId(6);
    const CHECKED_U32: TypeId = TypeId(8);
    let tbl = signed_and_checked_table();

    let run_case = |val_ty: TypeId,
                    pair_ty: TypeId,
                    cmp_op: BinaryOp,
                    cmp_left_is_x: bool,
                    step: u128,
                    join_from_both: bool| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 201,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![val_ty, val_ty],
                result: val_ty,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let body = b.block();
        let exit = b.block();
        let x = b.param(val_ty, NO_ORIGIN);
        let y = b.param(val_ty, NO_ORIGIN);
        let (l, r) = if cmp_left_is_x { (x, y) } else { (y, x) };
        let cmp = b.op(
            entry,
            OpKind::Binary {
                op: cmp_op,
                l,
                r,
                ty: val_ty,
            },
            BOOL,
            NO_ORIGIN,
        );
        let fallback = if join_from_both { body } else { exit };
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cmp,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, fallback)],
                default: BlockTarget::bare(body),
            },
        );
        let width = if val_ty == I64 {
            IntWidth::W64
        } else {
            IntWidth::W32
        };
        let step_val = b.op(
            body,
            OpKind::Const(ConstTree::Scalar { bits: step, width }),
            val_ty,
            NO_ORIGIN,
        );
        let pair = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::AddWithOverflow,
                l: x,
                r: step_val,
                ty: val_ty,
            },
            pair_ty,
            NO_ORIGIN,
        );
        let sum = b.op(
            body,
            OpKind::Field {
                base: pair,
                variant: None,
                field: 0,
            },
            val_ty,
            NO_ORIGIN,
        );
        let ovf = b.op(
            body,
            OpKind::Field {
                base: pair,
                variant: None,
                field: 1,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.effect(
            body,
            OpKind::Assert {
                cond: ovf,
                expected: false,
                msg: RAssertMessage::Overflow {
                    op: BinaryOp::Add,
                    left: x,
                    right: step_val,
                },
                track_caller: CallerLocation::None,
            },
            NO_ORIGIN,
        );
        b.terminate(body, RTerm::Return(Some(sum)));
        b.terminate(exit, RTerm::Return(Some(x)));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre-dce Func::verify");
        let mut probe = func.clone();
        let folded_signed = fold_signed_lt_step_overflow(&mut probe, &tbl);
        let changed = super::run(&mut func, &tbl);
        func.verify(&tbl).expect("post-dce Func::verify");
        let has_ovf_add = func.blocks.iter().any(|blk| {
            blk.all_ops().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Binary {
                        op: BinaryOp::AddWithOverflow,
                        ..
                    }
                )
            })
        });
        let has_assert = func.blocks.iter().any(|blk| {
            blk.all_ops()
                .any(|op| matches!(op.kind, OpKind::Assert { .. }))
        });
        (folded_signed, changed, has_ovf_add, has_assert)
    };

    // Positive cases: signed i32 Lt (`x < y`), signed i32 Gt (`y > x`), signed i64 Lt (`x < y`).
    for (ty, pair_ty, cmp_op, left_x) in [
        (I32, CHECKED_I32, BinaryOp::Lt, true),
        (I32, CHECKED_I32, BinaryOp::Gt, false),
        (I64, CHECKED_I64, BinaryOp::Lt, true),
    ] {
        let (folded_signed, changed, has_ovf_add, has_assert) =
            run_case(ty, pair_ty, cmp_op, left_x, 1, false);
        assert!(folded_signed);
        assert!(changed);
        assert!(
            !has_ovf_add,
            "signed x < y step + 1 should fold AddWithOverflow"
        );
        assert!(
            !has_assert,
            "signed x < y step + 1 overflow assert should fold away"
        );
    }

    // Negative cases: unsigned Lt, signed Le (`x <= y`), step + 2, non-dominated join block.
    for (label, ty, pair_ty, cmp_op, step, join) in [
        ("unsigned Lt", U32, CHECKED_U32, BinaryOp::Lt, 1u128, false),
        ("signed Le", I32, CHECKED_I32, BinaryOp::Le, 1u128, false),
        ("step + 2", I32, CHECKED_I32, BinaryOp::Lt, 2u128, false),
        ("non-dominated", I32, CHECKED_I32, BinaryOp::Lt, 1u128, true),
    ] {
        let (folded_signed, _, _, has_assert) = run_case(ty, pair_ty, cmp_op, true, step, join);
        assert!(
            !folded_signed,
            "{label} must not trigger fold_signed_lt_step_overflow"
        );
        assert!(has_assert, "{label} must preserve overflow Assert");
    }
}

#[test]
fn elide_redundant_copies_turns_fresh_chain_to_move_and_preserves_aliases() {
    const STRUCT: TypeId = TypeId(7);
    const FOUR_STRUCT: TypeId = TypeId(9);
    let tbl = signed_and_checked_table();

    // Positive: `Aggregate` -> `Copy` -> `Copy` -> `Return` becomes `Move`.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 202,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![I32],
                result: STRUCT,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let x = b.param(I32, NO_ORIGIN);
        let agg = b.op(
            entry,
            OpKind::Aggregate {
                ty: STRUCT,
                variant: 0,
                active_field: None,
                fields: vec![x],
            },
            STRUCT,
            NO_ORIGIN,
        );
        let c1 = b.op(entry, OpKind::Copy(agg), STRUCT, NO_ORIGIN);
        let c2 = b.op(entry, OpKind::Copy(c1), STRUCT, NO_ORIGIN);
        b.terminate(entry, RTerm::Return(Some(c2)));
        let mut func = b.finish();
        func.verify(&tbl).expect("pre-dce Func::verify");
        assert!(super::run(&mut func, &tbl));
        let copy_count = func.blocks[entry]
            .all_ops()
            .filter(|op| matches!(op.kind, OpKind::Copy(_)))
            .count();
        assert_eq!(
            copy_count, 0,
            "chained copies of fresh aggregate must become Move"
        );
    }

    // Negative + cross-block check: param copy, 2-use copy, and loop-body cross-block copy must
    // stay Copy, while a single-exec cross-block `entry -> next` fresh copy promotes to Move.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 203,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![I32, STRUCT],
                result: FOUR_STRUCT,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let lp = b.block();
        let exit = b.block();
        let x = b.param(I32, NO_ORIGIN);
        let p_struct = b.param(STRUCT, NO_ORIGIN);
        let copy_param = b.op(entry, OpKind::Copy(p_struct), STRUCT, NO_ORIGIN);
        let two_use_agg = b.op(
            entry,
            OpKind::Aggregate {
                ty: STRUCT,
                variant: 0,
                active_field: None,
                fields: vec![x],
            },
            STRUCT,
            NO_ORIGIN,
        );
        let u1 = b.op(entry, OpKind::Copy(two_use_agg), STRUCT, NO_ORIGIN);
        let u2 = b.op(entry, OpKind::Copy(two_use_agg), STRUCT, NO_ORIGIN);
        let loop_agg = b.op(
            entry,
            OpKind::Aggregate {
                ty: STRUCT,
                variant: 0,
                active_field: None,
                fields: vec![x],
            },
            STRUCT,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(lp)));
        let loop_copy = b.op(lp, OpKind::Copy(loop_agg), STRUCT, NO_ORIGIN);
        b.terminate(
            lp,
            RTerm::Switch {
                scrut: x,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(0, lp)],
                default: BlockTarget::new(exit, vec![loop_copy]),
            },
        );
        let loop_out = b.block_param(exit, STRUCT, NO_ORIGIN);
        let out = b.op(
            exit,
            OpKind::Aggregate {
                ty: FOUR_STRUCT,
                variant: 0,
                active_field: None,
                fields: vec![copy_param, u1, u2, loop_out],
            },
            FOUR_STRUCT,
            NO_ORIGIN,
        );
        b.terminate(exit, RTerm::Return(Some(out)));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre-dce Func::verify");
        assert!(!super::run(&mut func, &tbl));
        let remaining_copies: usize = func
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter(|op| matches!(op.kind, OpKind::Copy(_)))
            .count();
        assert_eq!(
            remaining_copies, 4,
            "param, 2-use, and loop-body cross-block Copy must remain Copy"
        );
    }
}

#[test]
fn call_result_fresh_owned_elides_copy_and_rejects_aliased_types() {
    use crate::jir::interns::BytesId;
    use crate::jir::repr::Op;
    use crate::jir::semantic::{CallSemantic, HostPayload};
    use crate::jir::types::{FieldDescriptor, FieldKey, TransparentField};
    use crate::jir::CallerLocation;

    const STRUCT: TypeId = TypeId(7);
    const REF_I32: TypeId = TypeId(20);
    const PTR_I32: TypeId = TypeId(21);
    const STRUCT_WITH_REF: TypeId = TypeId(22);
    const STRUCT_WITH_PTR: TypeId = TypeId(23);
    const UNSAFE_CELL_STRUCT: TypeId = TypeId(24);
    const UNION_STRUCT: TypeId = TypeId(25);

    let mut tbl = signed_and_checked_table();
    let make_desc = |id, kind, needs_clone, transparent, fields: Vec<FieldDescriptor>| {
        let shape = if matches!(kind, TypeKind::Tuple(_)) && !fields.is_empty() {
            JsShape::PositionalFields(IndexVec::from(fields))
        } else {
            JsShape::Plain
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::unknown(true),
            js: JsFacts {
                is_indirect: needs_clone,
                needs_clone,
                transparent,
                peeled: transparent.map_or(id, |t: TransparentField| t.ty),
                shape,
                ..JsFacts::plain(id)
            },
        }
    };
    tbl.insert(make_desc(
        REF_I32,
        TypeKind::Reference {
            pointee: I32,
            mutable: false,
        },
        false,
        None,
        Vec::new(),
    ));
    tbl.insert(make_desc(
        PTR_I32,
        TypeKind::RawPointer {
            pointee: I32,
            mutable: true,
        },
        false,
        None,
        Vec::new(),
    ));
    let f_ref = FieldDescriptor {
        key: FieldKey::Index(0),
        ty: REF_I32,
        offset: 0,
    };
    tbl.insert(make_desc(
        STRUCT_WITH_REF,
        TypeKind::Tuple(vec![REF_I32]),
        true,
        None,
        vec![f_ref],
    ));
    let f_ptr = FieldDescriptor {
        key: FieldKey::Index(0),
        ty: PTR_I32,
        offset: 0,
    };
    tbl.insert(make_desc(
        STRUCT_WITH_PTR,
        TypeKind::Tuple(vec![PTR_I32]),
        true,
        None,
        vec![f_ptr],
    ));
    let f_inner = FieldDescriptor {
        key: FieldKey::Index(0),
        ty: STRUCT,
        offset: 0,
    };
    tbl.insert(make_desc(
        UNSAFE_CELL_STRUCT,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 240,
            },
            args: vec![STRUCT],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::from(vec![f_inner.clone()]),
                meta: StructMeta::default(),
            },
        },
        true,
        Some(TransparentField {
            field: FieldIdx(0),
            ty: STRUCT,
        }),
        Vec::new(),
    ));
    tbl.insert(make_desc(
        UNION_STRUCT,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 241,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Union {
                name: StrId(0),
                fields: IndexVec::from(vec![f_inner]),
                opaque: false,
            },
        },
        true,
        None,
        Vec::new(),
    ));

    let direct_callee = RCallee::Direct {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 900,
            },
            instantiation: 0,
        },
        link_name: StrId(1),
    };

    let run_call_copy =
        |ty: TypeId, callee: RCallee, host: Option<HostPayload>, via_invoke: bool| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 242,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: ty,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let kind = OpKind::Call {
                callee,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: match host {
                    Some(payload) => CallSemantic::Host(payload),
                    None => CallSemantic::Ordinary,
                },
            };
            if via_invoke {
                let normal = b.block();
                let unwind = b.block();
                let res = b.value(ty, NO_ORIGIN);
                b.terminate(
                    entry,
                    RTerm::Invoke {
                        op: Box::new(
                            InvokeOp::try_from_op(Op {
                                result: Some(res),
                                origin: NO_ORIGIN,
                                kind,
                            })
                            .expect("throwing op"),
                        ),
                        normal: BlockTarget::bare(normal),
                        unwind: BlockTarget::bare(unwind),
                    },
                );
                let c = b.op(normal, OpKind::Copy(res), ty, NO_ORIGIN);
                b.terminate(normal, RTerm::Return(Some(c)));
                b.terminate(unwind, RTerm::Throw(None));
            } else {
                let res = b.op(entry, kind, ty, NO_ORIGIN);
                let c = b.op(entry, OpKind::Copy(res), ty, NO_ORIGIN);
                b.terminate(entry, RTerm::Return(Some(c)));
            }
            let mut func = b.finish();
            func.verify(&tbl).expect("pre-dce Func::verify");
            let changed = super::run(&mut func, &tbl);
            func.verify(&tbl).expect("post-dce Func::verify");
            let copies = func
                .blocks
                .iter()
                .flat_map(|blk| blk.all_ops())
                .filter(|op| matches!(op.kind, OpKind::Copy(_)))
                .count();
            (changed, copies)
        };

    // Positive: direct owned value Call (plain op and Invoke normal continuation) -> Move.
    let (changed, copies) = run_call_copy(STRUCT, direct_callee, None, false);
    assert!(changed && copies == 0, "owned Call result must elide Copy");
    let (changed, copies) = run_call_copy(STRUCT, direct_callee, None, true);
    assert!(
        changed && copies == 0,
        "owned Invoke Call result in private normal block must elide Copy"
    );

    // Negative: types containing references, raw pointers, UnsafeCell-shaped transparent clone
    // wrappers, unions, Runtime callees, and Host calls MUST keep Copy.
    for (label, ty, callee, host) in [
        ("ref field", STRUCT_WITH_REF, direct_callee, None),
        ("raw ptr field", STRUCT_WITH_PTR, direct_callee, None),
        (
            "transparent needs_clone",
            UNSAFE_CELL_STRUCT,
            direct_callee,
            None,
        ),
        ("union", UNION_STRUCT, direct_callee, None),
        (
            "runtime callee",
            STRUCT,
            RCallee::Runtime {
                member: StrId(2),
                sysroot: true,
            },
            None,
        ),
        (
            "host call",
            STRUCT,
            direct_callee,
            Some(HostPayload::Block(BytesId(0))),
        ),
    ] {
        let (_, copies) = run_call_copy(ty, callee, host, false);
        assert_eq!(copies, 1, "{label} must NOT mark Call result fresh_owned");
    }
}

#[test]
fn cross_block_readonly_copy_forwarding_and_barrier_soundness() {
    use crate::jir::semantic::CallSemantic;
    use crate::jir::types::{FieldDescriptor, FieldKey, VariantDescriptor};
    use crate::jir::CallerLocation;

    const STRUCT: TypeId = TypeId(7);
    const OUTER: TypeId = TypeId(30);
    const ENUM_TY: TypeId = TypeId(31);

    let mut tbl = signed_and_checked_table();
    let f_inner = FieldDescriptor {
        key: FieldKey::Index(0),
        ty: STRUCT,
        offset: 0,
    };
    tbl.insert(TypeDescriptor {
        id: OUTER,
        name: None,
        kind: TypeKind::Tuple(vec![STRUCT]),
        layout: LayoutFacts::unknown(true),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::PositionalFields(IndexVec::from(vec![f_inner])),
            ..JsFacts::plain(OUTER)
        },
    });
    tbl.insert(TypeDescriptor {
        id: ENUM_TY,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 250,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: StrId(1),
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: StrId(2),
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: I32,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::unknown(true),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(ENUM_TY)
        },
    });

    let effect_call = OpKind::Call {
        callee: RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 901,
                },
                instantiation: 0,
            },
            link_name: StrId(9),
        },
        args: Vec::new(),
        track_caller: CallerLocation::None,
        semantic: CallSemantic::Ordinary,
    };

    // Positive A: Cross-block Switch inspection (`Discriminant` in entry, scalar `Field` in b1,
    // `Copy` in b2) eliminates the outer `Copy(src)`, leaving 0 copies on b1 and 1 copy on b2.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 251,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![ENUM_TY],
                result: ENUM_TY,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let b1 = b.block();
        let b2 = b.block();
        let src = b.param(ENUM_TY, NO_ORIGIN);
        let c = b.op(entry, OpKind::Copy(src), ENUM_TY, NO_ORIGIN);
        let d = b.op(entry, OpKind::Discriminant(c), I32, NO_ORIGIN);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: d,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(1, b1)],
                default: BlockTarget::bare(b2),
            },
        );
        let f = b.op(
            b1,
            OpKind::Field {
                base: c,
                variant: Some(1),
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        let out1 = b.op(
            b1,
            OpKind::Aggregate {
                ty: ENUM_TY,
                variant: 1,
                active_field: None,
                fields: vec![f],
            },
            ENUM_TY,
            NO_ORIGIN,
        );
        b.terminate(b1, RTerm::Return(Some(out1)));
        let c2 = b.op(b2, OpKind::Copy(c), ENUM_TY, NO_ORIGIN);
        b.terminate(b2, RTerm::Return(Some(c2)));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre-dce verify");
        assert!(super::run(&mut func, &tbl));
        func.verify(&tbl).expect("post-dce verify");
        let entry_copies = func.blocks[entry]
            .all_ops()
            .filter(|op| matches!(op.kind, OpKind::Copy(_)))
            .count();
        let total_copies: usize = func
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter(|op| matches!(op.kind, OpKind::Copy(_)))
            .count();
        assert_eq!(
            entry_copies, 0,
            "entry Copy(src) must be forwarded and deleted"
        );
        assert_eq!(total_copies, 1, "only b2 should keep a single Copy(src)");
    }

    // Positive B (Case 2B): `outer_copy = Copy(src)` -> cross-block `inner = Field(outer_copy, 0)`
    // -> `Copy(inner)` forwards `outer_copy` to `src` and deletes `outer_copy`.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 252,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![OUTER, I32],
                result: STRUCT,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let b1 = b.block();
        let b2 = b.block();
        let src = b.param(OUTER, NO_ORIGIN);
        let cond = b.param(I32, NO_ORIGIN);
        let outer_copy = b.op(entry, OpKind::Copy(src), OUTER, NO_ORIGIN);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(0, b1)],
                default: BlockTarget::bare(b2),
            },
        );
        let inner = b.op(
            b1,
            OpKind::Field {
                base: outer_copy,
                variant: None,
                field: 0,
            },
            STRUCT,
            NO_ORIGIN,
        );
        let inner_copy = b.op(b1, OpKind::Copy(inner), STRUCT, NO_ORIGIN);
        b.terminate(b1, RTerm::Return(Some(inner_copy)));
        let fallback = b.op(
            b2,
            OpKind::Aggregate {
                ty: STRUCT,
                variant: 0,
                active_field: None,
                fields: vec![cond],
            },
            STRUCT,
            NO_ORIGIN,
        );
        b.terminate(b2, RTerm::Return(Some(fallback)));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre-dce verify");
        assert!(super::run(&mut func, &tbl));
        func.verify(&tbl).expect("post-dce verify");
        assert_eq!(
            func.blocks[entry]
                .all_ops()
                .filter(|op| matches!(op.kind, OpKind::Copy(_)))
                .count(),
            0,
            "outer Copy must be eliminated via Case 2B derived field forwarding"
        );
        assert_eq!(
            func.blocks[b1]
                .all_ops()
                .filter(|op| matches!(op.kind, OpKind::Copy(_)))
                .count(),
            1,
            "inner Copy must remain in b1"
        );
    }

    // Positive C: `Move(res)` on one Switch arm sinks `Copy(src)` off entry onto that arm only.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 253,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![STRUCT, I32],
                result: STRUCT,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let b1 = b.block();
        let b2 = b.block();
        let src = b.param(STRUCT, NO_ORIGIN);
        let cond = b.param(I32, NO_ORIGIN);
        let c = b.op(entry, OpKind::Copy(src), STRUCT, NO_ORIGIN);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(1, b1)],
                default: BlockTarget::bare(b2),
            },
        );
        let m = b.op(b1, OpKind::Move(c), STRUCT, NO_ORIGIN);
        b.terminate(b1, RTerm::Return(Some(m)));
        let fresh = b.op(
            b2,
            OpKind::Aggregate {
                ty: STRUCT,
                variant: 0,
                active_field: None,
                fields: vec![cond],
            },
            STRUCT,
            NO_ORIGIN,
        );
        b.terminate(b2, RTerm::Return(Some(fresh)));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre-dce verify");
        assert!(super::run(&mut func, &tbl));
        func.verify(&tbl).expect("post-dce verify");
        assert_eq!(
            func.blocks[entry]
                .all_ops()
                .filter(|op| matches!(op.kind, OpKind::Copy(_)))
                .count(),
            0,
            "entry Copy must sink to b1"
        );
        assert_eq!(
            func.blocks[b1]
                .all_ops()
                .filter(|op| matches!(op.kind, OpKind::Copy(_)))
                .count(),
            1,
            "b1 Move must become Copy(src)"
        );
    }

    // Negative A: Intervening Effect between Copy and cross-block Field MUST keep Copy.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 254,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![STRUCT],
                result: I32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let b1 = b.block();
        let src = b.param(STRUCT, NO_ORIGIN);
        let c = b.op(entry, OpKind::Copy(src), STRUCT, NO_ORIGIN);
        b.effect(entry, effect_call.clone(), NO_ORIGIN);
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(b1)));
        let f = b.op(
            b1,
            OpKind::Field {
                base: c,
                variant: None,
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(b1, RTerm::Return(Some(f)));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre-dce verify");
        super::run(&mut func, &tbl);
        func.verify(&tbl).expect("post-dce verify");
        let copies: usize = func
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter(|op| matches!(op.kind, OpKind::Copy(_)))
            .count();
        assert_eq!(
            copies, 1,
            "Effect barrier must block cross-block Copy forwarding"
        );
    }

    // Negative B: Intervening Move(src) between Copy and cross-block Field MUST keep Copy.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 255,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![STRUCT],
                result: I32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let b1 = b.block();
        let src = b.param(STRUCT, NO_ORIGIN);
        let c = b.op(entry, OpKind::Copy(src), STRUCT, NO_ORIGIN);
        let moved = b.op(entry, OpKind::Move(src), STRUCT, NO_ORIGIN);
        let moved_f = b.op(
            entry,
            OpKind::Field {
                base: moved,
                variant: None,
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(b1)));
        let f = b.op(
            b1,
            OpKind::Field {
                base: c,
                variant: None,
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        let sum = b.op(
            b1,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: moved_f,
                r: f,
                ty: I32,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(b1, RTerm::Return(Some(sum)));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre-dce verify");
        super::run(&mut func, &tbl);
        func.verify(&tbl).expect("post-dce verify");
        let copies: usize = func
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter(|op| matches!(op.kind, OpKind::Copy(_)))
            .count();
        assert_eq!(
            copies, 1,
            "Move(src) barrier must block cross-block Copy forwarding"
        );
    }

    // Negative C (Loop-backedge Effect): `c = Copy(src)` before loop; loop reads `Field(c)` FIRST,
    // THEN executes an `Effect` before jumping back to the loop header. On iteration 2 the `Effect`
    // lies on a path from `Copy(src)` to `Field(c)`, so forwarding MUST be rejected!
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 256,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![STRUCT, I32],
                result: I32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let latch = b.block();
        let exit = b.block();
        let src = b.param(STRUCT, NO_ORIGIN);
        let n = b.param(I32, NO_ORIGIN);
        let c = b.op(entry, OpKind::Copy(src), STRUCT, NO_ORIGIN);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![n])));

        let count = b.block_param(header, I32, NO_ORIGIN);
        let read_c = b.op(
            header,
            OpKind::Field {
                base: c,
                variant: None,
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: count,
                scrut_ty: I32,
                cases: vec![SwitchCase::new(0, BlockTarget::new(exit, vec![read_c]))],
                default: BlockTarget::bare(latch),
            },
        );

        b.effect(latch, effect_call, NO_ORIGIN);
        let one = b.op(latch, constant(1), I32, NO_ORIGIN);
        let next_count = b.op(
            latch,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: count,
                r: one,
                ty: I32,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(
            latch,
            RTerm::Goto(BlockTarget::new(header, vec![next_count])),
        );

        let exit_val = b.block_param(exit, I32, NO_ORIGIN);
        b.terminate(exit, RTerm::Return(Some(exit_val)));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre-dce verify");
        super::run(&mut func, &tbl);
        func.verify(&tbl).expect("post-dce verify");
        let copies: usize = func
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter(|op| matches!(op.kind, OpKind::Copy(_)))
            .count();
        assert_eq!(
            copies, 1,
            "loop-backedge Effect after read must block cross-block Copy forwarding"
        );
    }
}

#[test]
fn const_ref_null_niche_deref_and_discriminant_fold() {
    use crate::jir::types::{FieldDescriptor, FieldKey, PointerForm, VariantDescriptor};

    const I8: TypeId = TypeId(10);
    const BOOL: TypeId = TypeId(11);
    const ORDERING: TypeId = TypeId(12);
    const OPT_ORDERING: TypeId = TypeId(13);
    const REF_OPT_ORDERING: TypeId = TypeId(14);
    const REF_ORDERING: TypeId = TypeId(15);

    let def_id = |local_hash| DefinitionId {
        crate_id: 0,
        local_hash,
    };
    let mut tbl = table();
    let base_js = JsFacts::plain;
    tbl.insert(TypeDescriptor {
        id: I8,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: true,
                width: IntWidth::W8,
            }),
            ..base_js(I8)
        },
    });
    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: base_js(BOOL),
    });
    tbl.insert(TypeDescriptor {
        id: ORDERING,
        name: None,
        kind: TypeKind::Adt {
            def: def_id(410),
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: StrId(1),
                        fields: IndexVec::new(),
                        logical_discr: -1,
                    },
                    VariantDescriptor {
                        name: StrId(2),
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: StrId(3),
                        fields: IndexVec::new(),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: JsFacts {
            shape: JsShape::Enum(mires_object::jir::types::WireEnumRepr::Number {
                width: IntWidth::W8,
                signed: true,
            }),
            ..base_js(ORDERING)
        },
    });
    tbl.insert(TypeDescriptor {
        id: OPT_ORDERING,
        name: None,
        kind: TypeKind::Adt {
            def: def_id(411),
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: StrId(4),
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: StrId(5),
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: ORDERING,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: JsFacts {
            shape: JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
            ..base_js(OPT_ORDERING)
        },
    });
    tbl.set_specialized_enum_repr(
        OPT_ORDERING,
        mires_object::jir::types::SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );
    tbl.insert(TypeDescriptor {
        id: REF_OPT_ORDERING,
        name: None,
        kind: TypeKind::Reference {
            pointee: OPT_ORDERING,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..base_js(REF_OPT_ORDERING)
        },
    });
    tbl.insert(TypeDescriptor {
        id: REF_ORDERING,
        name: None,
        kind: TypeKind::Reference {
            pointee: ORDERING,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..base_js(REF_ORDERING)
        },
    });

    let mut b = FuncBuilder::new(
        ItemId {
            definition: def_id(400),
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![ORDERING],
            result: BOOL,
        },
    );
    let lhs_ord = b.param(ORDERING, NO_ORIGIN);
    let entry = FuncBuilder::ENTRY;
    let rhs_ref = b.op(
        entry,
        OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Variant {
            variant: VariantIdx(1),
            fields: vec![ConstTree::Variant {
                variant: VariantIdx(0),
                fields: Vec::new(),
            }],
        }))),
        REF_OPT_ORDERING,
        NO_ORIGIN,
    );
    let rhs_opt = b.op(entry, OpKind::Deref(rhs_ref), OPT_ORDERING, NO_ORIGIN);
    let rhs_opt_discr = b.op(entry, OpKind::Discriminant(rhs_opt), I8, NO_ORIGIN);
    let some_blk = b.block();
    let none_blk = b.block();
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: rhs_opt_discr,
            scrut_ty: I8,
            cases: vec![SwitchCase::bare(0, none_blk)],
            default: BlockTarget::bare(some_blk),
        },
    );
    let f_val = b.op(
        none_blk,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W8,
        }),
        BOOL,
        NO_ORIGIN,
    );
    b.terminate(none_blk, RTerm::Return(Some(f_val)));

    let rhs_ord_ref = b.op(
        some_blk,
        OpKind::BorrowView {
            root: Root::Value(rhs_ref),
            path: vec![
                Proj::Deref,
                Proj::Downcast { variant: 1 },
                Proj::Field {
                    field: 0,
                    ty: ORDERING,
                },
            ],
            mutable: false,
        },
        REF_ORDERING,
        NO_ORIGIN,
    );
    let rhs_ord = b.op(some_blk, OpKind::Deref(rhs_ord_ref), ORDERING, NO_ORIGIN);
    let lhs_d = b.op(some_blk, OpKind::Discriminant(lhs_ord), I8, NO_ORIGIN);
    let rhs_d = b.op(some_blk, OpKind::Discriminant(rhs_ord), I8, NO_ORIGIN);
    let eq = b.op(
        some_blk,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: lhs_d,
            r: rhs_d,
            ty: I8,
        },
        BOOL,
        NO_ORIGIN,
    );
    b.terminate(some_blk, RTerm::Return(Some(eq)));

    let mut func = b.finish();
    func.verify(&tbl).expect("pre-dce Func::verify");
    assert!(super::run(&mut func, &tbl));
    func.verify(&tbl).expect("post-dce Func::verify");
    for blk in &func.blocks {
        for op in blk.all_ops() {
            assert!(
                !matches!(op.kind, OpKind::Const(ConstTree::Reference(_))),
                "promoted constant reference must be eliminated: {op:?}"
            );
            assert!(
                !matches!(op.kind, OpKind::Deref(_) | OpKind::BorrowView { .. }),
                "deref/borrow of promoted constant must be eliminated: {op:?}"
            );
        }
    }
    assert!(
        func.blocks.iter().flat_map(|blk| blk.all_ops()).any(|op| {
            matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar {
                    bits: 255,
                    width: IntWidth::W8
                })
            )
        }),
        "Ordering::Less discriminant must fold to -1i8 (255u8)"
    );
}

#[test]
fn async_resume_ty_ref_raw_roundtrip_elided_across_invoke() {
    use crate::jir::types::{FieldDescriptor, FieldKey, PointerForm};

    const CONTEXT: TypeId = TypeId(20);
    const MUT_CONTEXT: TypeId = TypeId(21);
    const RAW_CONTEXT: TypeId = TypeId(22);
    const NONNULL_CONTEXT: TypeId = TypeId(23);
    const RESUME_TY: TypeId = TypeId(24);

    let def_id = |local_hash| DefinitionId {
        crate_id: 0,
        local_hash,
    };
    let mut tbl = table();
    let base_js = JsFacts::plain;
    let ctx_fields = IndexVec::from(vec![FieldDescriptor {
        key: FieldKey::Index(0),
        ty: I32,
        offset: 0,
    }]);
    tbl.insert(TypeDescriptor {
        id: CONTEXT,
        name: None,
        kind: TypeKind::Adt {
            def: def_id(420),
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: StrId(1),
                fields: ctx_fields,
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..base_js(CONTEXT)
        },
    });
    tbl.insert(TypeDescriptor {
        id: MUT_CONTEXT,
        name: None,
        kind: TypeKind::Reference {
            pointee: CONTEXT,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..base_js(MUT_CONTEXT)
        },
    });
    tbl.insert(TypeDescriptor {
        id: RAW_CONTEXT,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: CONTEXT,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..base_js(RAW_CONTEXT)
        },
    });
    let nn_fields = IndexVec::from(vec![FieldDescriptor {
        key: FieldKey::Transparent,
        ty: RAW_CONTEXT,
        offset: 0,
    }]);
    tbl.insert(TypeDescriptor {
        id: NONNULL_CONTEXT,
        name: None,
        kind: TypeKind::Adt {
            def: def_id(421),
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: StrId(2),
                fields: nn_fields,
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            peeled: RAW_CONTEXT,
            shape: JsShape::Pointer(PointerForm::Slot),
            ..base_js(NONNULL_CONTEXT)
        },
    });
    let rt_fields = IndexVec::from(vec![FieldDescriptor {
        key: FieldKey::Index(0),
        ty: NONNULL_CONTEXT,
        offset: 0,
    }]);
    tbl.insert(TypeDescriptor {
        id: RESUME_TY,
        name: None,
        kind: TypeKind::Adt {
            def: def_id(422),
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: StrId(3),
                fields: rt_fields,
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..base_js(RESUME_TY)
        },
    });

    // Positive case: async coroutine ResumeTy round-trip across Switch + Move + Invoke.
    let mut b = FuncBuilder::new(
        ItemId {
            definition: def_id(401),
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 2,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![I32, MUT_CONTEXT],
            result: I32,
        },
    );
    let tag = b.param(I32, NO_ORIGIN);
    let cx = b.param(MUT_CONTEXT, NO_ORIGIN);
    let entry = FuncBuilder::ENTRY;
    let nn = b.op(
        entry,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: cx,
            from: MUT_CONTEXT,
            to: NONNULL_CONTEXT,
        },
        NONNULL_CONTEXT,
        NO_ORIGIN,
    );
    let resume = b.op(
        entry,
        OpKind::Aggregate {
            ty: RESUME_TY,
            variant: 0,
            active_field: None,
            fields: vec![nn],
        },
        RESUME_TY,
        NO_ORIGIN,
    );
    let arm0 = b.block();
    let arm1 = b.block();
    let poll_blk = b.block();
    let done_blk = b.block();
    let unwind_blk = b.block();
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: tag,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, arm0)],
            default: BlockTarget::bare(arm1),
        },
    );
    b.terminate(arm0, RTerm::Goto(BlockTarget::new(poll_blk, vec![resume])));
    let moved_resume = b.op(arm1, OpKind::Move(resume), RESUME_TY, NO_ORIGIN);
    b.terminate(
        arm1,
        RTerm::Goto(BlockTarget::new(poll_blk, vec![moved_resume])),
    );

    let rt_param = b.block_param(poll_blk, RESUME_TY, NO_ORIGIN);
    let extracted_nn = b.op(
        poll_blk,
        OpKind::Field {
            base: rt_param,
            variant: None,
            field: 0,
        },
        NONNULL_CONTEXT,
        NO_ORIGIN,
    );
    let recovered_cx = b.op(
        poll_blk,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: extracted_nn,
            from: NONNULL_CONTEXT,
            to: MUT_CONTEXT,
        },
        MUT_CONTEXT,
        NO_ORIGIN,
    );
    let poll_res = b.invoke_op(
        poll_blk,
        CallLikeThrowingOpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: def_id(402),
                    instantiation: 0,
                },
                link_name: StrId(10),
            },
            args: vec![recovered_cx],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        NO_ORIGIN,
        BlockTarget::bare(done_blk),
        BlockTarget::bare(unwind_blk),
    );
    b.terminate(done_blk, RTerm::Return(Some(poll_res)));
    b.terminate(unwind_blk, RTerm::Throw(None));

    let mut func = b.finish();
    func.verify(&tbl).expect("pre-dce Func::verify");
    assert!(super::run(&mut func, &tbl));
    func.verify(&tbl).expect("post-dce Func::verify");
    for blk in &func.blocks {
        for op in blk.all_ops() {
            assert!(
                !matches!(
                    op.kind,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        ..
                    }
                ),
                "ResumeTy ref->raw->ref Transmute must be elided: {op:?}"
            );
            assert!(
                !matches!(op.kind, OpKind::Aggregate { ty, .. } if ty == RESUME_TY),
                "ResumeTy wrapper Aggregate must be elided: {op:?}"
            );
        }
    }

    // Loop-carried cycle case: mutually recursive ResumeTy block parameters across `loop_hdr <-> poll_blk`
    // (matching `while ... { fut.await }` coroutines).
    let mut b_loop = FuncBuilder::new(
        ItemId {
            definition: def_id(406),
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 2,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![I32, MUT_CONTEXT],
            result: I32,
        },
    );
    let l_tag = b_loop.param(I32, NO_ORIGIN);
    let l_cx = b_loop.param(MUT_CONTEXT, NO_ORIGIN);
    let l_entry = FuncBuilder::ENTRY;
    let l_nn = b_loop.op(
        l_entry,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: l_cx,
            from: MUT_CONTEXT,
            to: NONNULL_CONTEXT,
        },
        NONNULL_CONTEXT,
        NO_ORIGIN,
    );
    let l_resume = b_loop.op(
        l_entry,
        OpKind::Aggregate {
            ty: RESUME_TY,
            variant: 0,
            active_field: None,
            fields: vec![l_nn],
        },
        RESUME_TY,
        NO_ORIGIN,
    );
    let l_hdr = b_loop.block();
    let l_poll = b_loop.block();
    let l_done = b_loop.block();
    let l_unwind = b_loop.block();
    b_loop.terminate(
        l_entry,
        RTerm::Switch {
            scrut: l_tag,
            scrut_ty: I32,
            cases: vec![SwitchCase::new(0, BlockTarget::new(l_hdr, vec![l_resume]))],
            default: BlockTarget::new(l_poll, vec![l_resume]),
        },
    );
    let hdr_rt = b_loop.block_param(l_hdr, RESUME_TY, NO_ORIGIN);
    b_loop.terminate(l_hdr, RTerm::Goto(BlockTarget::new(l_poll, vec![hdr_rt])));
    let poll_rt = b_loop.block_param(l_poll, RESUME_TY, NO_ORIGIN);
    let poll_nn = b_loop.op(
        l_poll,
        OpKind::Field {
            base: poll_rt,
            variant: None,
            field: 0,
        },
        NONNULL_CONTEXT,
        NO_ORIGIN,
    );
    let poll_cx = b_loop.op(
        l_poll,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: poll_nn,
            from: NONNULL_CONTEXT,
            to: MUT_CONTEXT,
        },
        MUT_CONTEXT,
        NO_ORIGIN,
    );
    let poll_out = b_loop.invoke_op(
        l_poll,
        CallLikeThrowingOpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: def_id(407),
                    instantiation: 0,
                },
                link_name: StrId(12),
            },
            args: vec![poll_cx],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        NO_ORIGIN,
        BlockTarget::bare(l_done),
        BlockTarget::bare(l_unwind),
    );
    b_loop.terminate(
        l_done,
        RTerm::Switch {
            scrut: poll_out,
            scrut_ty: I32,
            cases: vec![SwitchCase::new(0, BlockTarget::new(l_hdr, vec![poll_rt]))],
            default: BlockTarget::bare(l_unwind),
        },
    );
    b_loop.terminate(l_unwind, RTerm::Return(Some(l_tag)));

    let mut func_loop = b_loop.finish();
    func_loop.verify(&tbl).expect("pre-dce loop Func::verify");
    assert!(super::run(&mut func_loop, &tbl));
    func_loop.verify(&tbl).expect("post-dce loop Func::verify");
    for blk in &func_loop.blocks {
        for op in blk.all_ops() {
            assert!(
                !matches!(
                    op.kind,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        ..
                    }
                ),
                "loop-carried ResumeTy Transmute must be elided: {op:?}"
            );
            assert!(
                !matches!(op.kind, OpKind::Aggregate { ty, .. } if ty == RESUME_TY),
                "loop-carried ResumeTy Aggregate must be elided: {op:?}"
            );
        }
    }

    // Negative case: escaping `NonNull<Context>` passed to an external call must stay boxed.
    let mut b2 = FuncBuilder::new(
        ItemId {
            definition: def_id(403),
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![MUT_CONTEXT],
            result: I32,
        },
    );
    let cx2 = b2.param(MUT_CONTEXT, NO_ORIGIN);
    let nn2 = b2.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: cx2,
            from: MUT_CONTEXT,
            to: NONNULL_CONTEXT,
        },
        NONNULL_CONTEXT,
        NO_ORIGIN,
    );
    let back_ref = b2.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: nn2,
            from: NONNULL_CONTEXT,
            to: MUT_CONTEXT,
        },
        MUT_CONTEXT,
        NO_ORIGIN,
    );
    let res2 = b2.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: def_id(404),
                    instantiation: 0,
                },
                link_name: StrId(11),
            },
            args: vec![nn2, back_ref],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        NO_ORIGIN,
    );
    b2.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res2)));

    let mut func2 = b2.finish();
    func2.verify(&tbl).expect("pre-dce neg Func::verify");
    assert!(!super::run(&mut func2, &tbl));
    let transmute_count = func2.blocks[RBlockId(0)]
        .all_ops()
        .filter(|op| {
            matches!(
                op.kind,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    ..
                }
            )
        })
        .count();
    assert_eq!(
        transmute_count, 2,
        "escaping NonNull must preserve ref->raw and raw->ref"
    );
}

#[test]
fn dead_nop_call_and_single_store_cell_are_eliminated() {
    use crate::jir::types::PointerForm;

    const RAW_I32: TypeId = TypeId(30);
    let mut tbl = table();
    tbl.insert(TypeDescriptor {
        id: RAW_I32,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: I32,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(RAW_I32)
        },
    });

    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 405,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![I32],
            result: I32,
        },
    );
    let x = b.param(I32, NO_ORIGIN);
    let cell = b.cell(I32, true, NO_ORIGIN);
    let entry = FuncBuilder::ENTRY;
    b.effect(entry, OpKind::CellAlloc(cell), NO_ORIGIN);
    b.effect(entry, OpKind::CellStore { cell, v: x }, NO_ORIGIN);
    let raw = b.op(
        entry,
        OpKind::RawView {
            root: Root::Cell(cell),
            path: Vec::new(),
            mutable: true,
        },
        RAW_I32,
        NO_ORIGIN,
    );
    b.effect(
        entry,
        OpKind::Call {
            callee: RCallee::Nop,
            args: vec![raw],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        NO_ORIGIN,
    );
    let loaded = b.op(entry, OpKind::CellLoad(cell), I32, NO_ORIGIN);
    b.terminate(entry, RTerm::Return(Some(loaded)));

    let mut func = b.finish();
    func.verify(&tbl).expect("pre-dce Func::verify");
    assert!(super::run(&mut func, &tbl));
    func.verify(&tbl).expect("post-dce Func::verify");
    for op in func.blocks[RBlockId(0)].all_ops() {
        assert!(
            !matches!(
                op.kind,
                OpKind::Call {
                    callee: RCallee::Nop,
                    ..
                } | OpKind::RawView { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellStore { .. }
                    | OpKind::CellLoad(_)
            ),
            "dead Nop call, RawView, and single-store cell must all vanish: {op:?}"
        );
    }
}

#[test]
fn cfg_cache_reuses_and_invalidates_on_cfg_change() {
    let tbl = table();
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let live = b.block();
    let dead = b.block();
    let scrut = b.op(entry, constant(1), I32, NO_ORIGIN);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(1, live)],
            default: BlockTarget::bare(dead),
        },
    );
    let ret = b.op(live, constant(7), I32, NO_ORIGIN);
    b.terminate(live, RTerm::Return(Some(ret)));
    let dead_v = b.op(dead, constant(9), I32, NO_ORIGIN);
    b.terminate(dead, RTerm::Return(Some(dead_v)));

    let mut func = b.finish();
    let mut cfg = CfgCache::new();
    assert!(cfg.get_cached().is_none());
    assert_eq!(cfg.doms(&func).rpo.len(), 3);
    assert!(cfg.get_cached().is_some());

    // Folding the constant switch mutates the CFG; recording its CfgMutation drops stale dominators.
    let mut witnesses = Vec::new();
    assert!(cfg.record(
        FuncMut::track(&mut func, |fm| {
            super::const_fold::fold_constant_switches(
                fm,
                &tbl,
                &mut witnesses,
                &mut RoundCache::new(),
                &mut super::DceScratch::default(),
            )
        })
        .0
    ));
    assert!(cfg.get_cached().is_none());
    assert_eq!(cfg.doms(&func).rpo.len(), 2);

    assert!(cfg.record(super::jump_thread::remove_unreachable_blocks(
        &mut func, &cfg
    )));
    assert!(cfg.get_cached().is_none());
    assert_eq!(cfg.doms(&func).rpo.len(), 2);
    assert_eq!(func.blocks.len(), 2);
    assert!(!cfg.record(super::jump_thread::remove_unreachable_blocks(
        &mut func, &cfg
    )));
}

/// The corpus property test: every fixture function the pass changes still verifies and still
/// means the same thing.
///
/// The verify half is the one that earns its keep — deleting a definition and leaving its
/// `ValueDef` behind is what `Func::verify` rejects with "value vN is never defined", and it
/// declines the item rather than failing the build, so nothing else would notice. The corpus is
/// whatever `build/` holds; on a checkout that has not run the suites the test finds nothing and
/// passes, and says so — unless `MIRES_SSA_FIXTURES_REQUIRED=1` says the corpus must be there.
mod corpus {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    use mires_interp::Value;
    use mires_object::object;

    use crate::jir::interns::StrId;
    use crate::jir::repr::Func;
    use crate::jir::semantic::TypeId;
    use crate::jir::types::TypeTable;
    use crate::lower::ssa;

    /// Argument vectors and interpreter steps per function: the interpreter runs twice per vector.
    const SETS: usize = 4;
    const STEPS: u64 = 5_000;

    #[derive(Default)]
    struct Counts {
        functions: usize,
        changed: usize,
        agreed: usize,
        skipped: usize,
        verify_failures: Vec<String>,
        mismatches: Vec<String>,
    }

    #[test]
    fn dce_preserves_fixture_semantics() {
        // A deep body recurses through its blocks on the way up.
        std::thread::Builder::new()
            .stack_size(512 << 20)
            .spawn(run_corpus)
            .expect("spawn")
            .join()
            .expect("fixture thread");
    }

    fn run_corpus() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../build");
        let mut paths = Vec::new();
        walk(&root, &mut paths);
        let mut counts = Counts::default();
        for path in &paths {
            check_object(&path.display().to_string(), path, &mut counts);
        }
        eprintln!(
            "dce property: {} functions, {} changed, {} argument sets agreed, {} skipped, \
             {} verify failures, {} mismatches",
            counts.functions,
            counts.changed,
            counts.agreed,
            counts.skipped,
            counts.verify_failures.len(),
            counts.mismatches.len(),
        );
        for failure in counts.verify_failures.iter().take(10) {
            eprintln!("  VERIFY   {failure}");
        }
        for mismatch in counts.mismatches.iter().take(10) {
            eprintln!("  MISMATCH {mismatch}");
        }
        ssa::check::require_fixtures(counts.functions, "dce property");
        assert!(counts.verify_failures.is_empty(), "verify failures");
        assert!(counts.mismatches.is_empty(), "functions changed meaning");
    }

    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
        entries.sort();
        for path in entries {
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
            if path.is_dir() {
                if matches!(
                    name.as_deref(),
                    Some("hostmacro-discover" | "sysroot-cache" | "sysroots" | "target")
                ) {
                    continue;
                }
                walk(&path, out);
            } else if path.extension().is_some_and(|ext| ext == "o") {
                out.push(path);
            }
        }
    }

    fn check_object(label: &str, path: &Path, counts: &mut Counts) {
        let Ok(bytes) = std::fs::read(path) else {
            return;
        };
        if !object::is_object(&bytes) {
            return;
        }
        let Ok(Some(object)) = object::read(&bytes) else {
            return;
        };
        let interns = object.interns().expect("object interns should decode");
        let table = &interns.types;
        // The result type of every function in the object, so a stubbed call can return a value
        // of the type the caller reads back rather than one opaque token for all of them.
        let mut decoded = Vec::new();
        let mut results: BTreeMap<StrId, TypeId> = BTreeMap::new();
        for record in &object.records {
            let item = &record.summary;
            let Ok(Some((body, origins))) = object.decode_verified(item) else {
                continue;
            };
            let Some(fn_body) = body.as_fn() else {
                continue;
            };
            if let Some(id) = interns.str_id(item.key.link_name.as_str()) {
                results.insert(id, fn_body.signature.result);
            }
            decoded.push((item.key.link_name.clone(), body, origins));
        }
        for (name, body, origins) in decoded {
            let Ok(before) = ssa::build(&body, Some(&origins), table, interns) else {
                continue;
            };
            counts.functions += 1;
            let mut after = before.as_func().clone();
            if !super::super::run(&mut after, table) {
                continue;
            }
            counts.changed += 1;
            if let Err(error) = after.verify(table) {
                counts
                    .verify_failures
                    .push(format!("{label} {name}: {error}"));
                continue;
            }
            let Some(sets) = ssa::check::argument_sets(
                &before
                    .params()
                    .iter()
                    .map(|param| before.values[*param].ty)
                    .collect::<Vec<_>>(),
                table,
            ) else {
                continue;
            };
            for set in sets.iter().take(SETS) {
                match compare(&before, &after, table, interns, &results, set) {
                    None => counts.agreed += 1,
                    Some(None) => counts.skipped += 1,
                    Some(Some(why)) => counts.mismatches.push(format!("{label} {name}: {why}")),
                }
            }
        }
    }

    /// `None` when the two runs agree, `Some(None)` when the comparison says nothing.
    #[expect(
        clippy::option_option,
        reason = "distinguishes agreement (None), inconclusive (Some(None)), and divergence (Some(Some(_)))"
    )]
    fn compare(
        before: &Func,
        after: &Func,
        table: &TypeTable,
        interns: &crate::jir::interns::Interns,
        results: &BTreeMap<StrId, TypeId>,
        set: &[(Value, Option<Value>)],
    ) -> Option<Option<String>> {
        match ssa::check::compare_funcs(before, after, table, interns, results, set, STEPS) {
            ssa::check::Verdict::Agree => None,
            ssa::check::Verdict::Skipped(_) => Some(None),
            ssa::check::Verdict::Mismatch(why) => Some(Some(why)),
        }
    }
}

#[test]
fn aligned_ptr_bitand_folds_only_below_alignment() {
    use crate::jir::types::PointerForm;

    const U32: TypeId = TypeId(10);
    const PTR_U32: TypeId = TypeId(11);

    let mut types = TypeTable::new();
    types.insert(TypeDescriptor {
        id: U32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(U32)
        },
    });
    types.insert(TypeDescriptor {
        id: PTR_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..JsFacts::plain(PTR_U32)
        },
    });

    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let cell = b.cell(U32, false, NO_ORIGIN);
    let ptr = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Cell(cell),
            path: Vec::new(),
            mutable: false,
        },
        PTR_U32,
        NO_ORIGIN,
    );
    let bits = b.op(
        entry,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: ptr,
            from: PTR_U32,
            to: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let mask_low = b.op(entry, constant(3), U32, NO_ORIGIN);
    let mask_high = b.op(entry, constant(4), U32, NO_ORIGIN);
    let folded_low = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l: bits,
            r: mask_low,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let kept_high = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l: bits,
            r: mask_high,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let sum = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::BitOr,
            l: folded_low,
            r: kept_high,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b.terminate(entry, RTerm::Return(Some(sum)));
    let mut func = b.finish();

    assert!(
        FuncMut::track(&mut func, |fm| {
            const_fold::fold_bitand_and_aligned_ptrs(
                fm,
                &types,
                &mut RoundCache::new(),
                true,
                &mut super::DceScratch::default(),
            )
        })
        .0
    );
    let low_op = func.blocks[entry]
        .plain_ops
        .iter()
        .find(|op| op.result == Some(folded_low))
        .expect("low op exists");
    assert!(matches!(
        low_op.kind,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32
        })
    ));
    let high_op = func.blocks[entry]
        .plain_ops
        .iter()
        .find(|op| op.result == Some(kept_high))
        .expect("high op exists");
    assert!(matches!(
        high_op.kind,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            ..
        }
    ));
}

/// A transparent single-field wrapper struct (`struct S(Result<i32, ()>)`) stores its `ConstTree`
/// directly at the inner enum's type. Projecting field 0 through `&S(Err(()))` must preserve
/// `ConstTree::Variant { variant: 1, .. }` (not index into the enum's fields and yield `Unit`),
/// while `Discriminant(S)` itself must still fold to `0` (a struct has one variant).
#[test]
fn transparent_wrapper_const_ref_projection_and_discriminant_stay_sound() {
    use crate::jir::types::{
        FieldDescriptor, FieldKey, PointerForm, TransparentField, VariantDescriptor,
    };

    const UNIT: TypeId = TypeId(20);
    const RESULT: TypeId = TypeId(21);
    const WRAPPER: TypeId = TypeId(22);
    const REF_WRAPPER: TypeId = TypeId(23);
    const REF_RESULT: TypeId = TypeId(24);
    const U8: TypeId = TypeId(25);

    let mut types = table();
    types.insert(TypeDescriptor {
        id: UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(UNIT),
    });
    types.insert(TypeDescriptor {
        id: U8,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W8,
            }),
            ..JsFacts::plain(U8)
        },
    });
    types.insert(TypeDescriptor {
        id: RESULT,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 21,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: StrId(0),
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: I32,
                            offset: 0,
                        }]),
                        logical_discr: 5,
                    },
                    VariantDescriptor {
                        name: StrId(0),
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: UNIT,
                            offset: 0,
                        }]),
                        logical_discr: 9,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: Some(VariantIdx(0)),
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::unknown(true),
        js: JsFacts {
            shape: JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(RESULT)
        },
    });
    types.insert(TypeDescriptor {
        id: WRAPPER,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 22,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: RESULT,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::unknown(true),
        js: JsFacts {
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: RESULT,
            }),
            ..JsFacts::plain(RESULT)
        },
    });
    for (ref_id, pointee) in [(REF_WRAPPER, WRAPPER), (REF_RESULT, RESULT)] {
        types.insert(TypeDescriptor {
            id: ref_id,
            name: None,
            kind: TypeKind::Reference {
                pointee,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(ref_id)
            },
        });
    }

    let err_tree = ConstTree::Variant {
        variant: VariantIdx(1),
        fields: vec![ConstTree::Unit],
    };
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let ref_s = b.op(
        entry,
        OpKind::Const(ConstTree::Reference(Box::new(err_tree))),
        REF_WRAPPER,
        NO_ORIGIN,
    );
    let ref_inner = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(ref_s),
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: RESULT,
                },
            ],
            mutable: false,
        },
        REF_RESULT,
        NO_ORIGIN,
    );
    let inner_val = b.op(entry, OpKind::Deref(ref_inner), RESULT, NO_ORIGIN);
    let inner_discr = b.op(entry, OpKind::Discriminant(inner_val), U8, NO_ORIGIN);
    let wrapper_val = b.op(entry, OpKind::Deref(ref_s), WRAPPER, NO_ORIGIN);
    let wrapper_discr = b.op(entry, OpKind::Discriminant(wrapper_val), U8, NO_ORIGIN);
    let sum = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: inner_discr,
            r: wrapper_discr,
            ty: U8,
        },
        U8,
        NO_ORIGIN,
    );
    b.terminate(entry, RTerm::Return(Some(sum)));
    let mut func = b.finish();
    func.sig.result = U8;
    func.verify(&types).expect("fixture verifies");

    assert!(
        FuncMut::track(&mut func, |fm| const_fold::fold_const_ref_derefs(
            fm, &types, None
        ))
        .0
    );
    assert!(
        FuncMut::track(&mut func, |fm| {
            const_fold::fold_constant_discriminants(
                fm,
                &types,
                None,
                &mut CfgCache::new(),
                &mut RoundCache::new(),
                &mut DceScratch::default(),
            )
        })
        .0
    );
    func.verify(&types).expect("folded IR verifies");

    let inner_discr_op = func.blocks[entry]
        .plain_ops
        .iter()
        .find(|op| op.result == Some(inner_discr))
        .expect("inner_discr op");
    assert!(
        matches!(
            inner_discr_op.kind,
            OpKind::Const(ConstTree::Scalar {
                bits: 9,
                width: IntWidth::W8
            })
        ),
        "projected Result::Err discriminant must fold to 9, got {:?}",
        inner_discr_op.kind
    );
    let wrapper_discr_op = func.blocks[entry]
        .plain_ops
        .iter()
        .find(|op| op.result == Some(wrapper_discr))
        .expect("wrapper_discr op");
    assert!(
        matches!(
            wrapper_discr_op.kind,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8
            })
        ),
        "transparent struct wrapper discriminant must fold to 0 (not inner enum's 5 or 9), got {:?}",
        wrapper_discr_op.kind
    );
}

/// Regression for `num-bigint` (`release-speed`): `remove_trivial_params` must never rematerialize
/// a fresh `OpKind::Const` for an indirect aggregate constant that was mutated via `BorrowView`
/// (neither via single-edge `moved` fallthrough nor via two-edge constant merging).
#[test]
fn mutated_indirect_const_param_is_never_rematerialized() {
    use crate::jir::types::PointerForm;

    const MUT_REF_OPTION: TypeId = TypeId(30);
    let mut types = option_table();
    types.insert(TypeDescriptor {
        id: MUT_REF_OPTION,
        name: None,
        kind: TypeKind::Reference {
            pointee: OPTION,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..JsFacts::plain(MUT_REF_OPTION)
        },
    });
    let zero_tree = ConstTree::Variant {
        variant: VariantIdx(0),
        fields: Vec::new(),
    };
    let mutate_callee = RCallee::Direct {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 1,
            },
            instantiation: 0,
        },
        link_name: StrId(0),
    };

    // Case 1: single-edge indirect `Const` mutated in place, flowing into a moved block param.
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let join = b.block();
        let param = b.block_param(join, OPTION, NO_ORIGIN);
        let init = b.op(entry, OpKind::Const(zero_tree.clone()), OPTION, NO_ORIGIN);
        let mut_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(init),
                path: Vec::new(),
                mutable: true,
            },
            MUT_REF_OPTION,
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::Call {
                callee: mutate_callee,
                args: vec![mut_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Goto(BlockTarget::new(join, vec![init])));
        let moved = b.op(join, OpKind::Move(param), OPTION, NO_ORIGIN);
        b.terminate(join, RTerm::Return(Some(moved)));
        let mut func = b.finish();
        func.sig.result = OPTION;
        func.verify(&types).expect("case 1 verifies");

        run(&mut func, &types);
        func.verify(&types).expect("case 1 verifies after DCE");
        assert!(
            !func.blocks[RBlockId(1)]
                .all_ops()
                .any(|op| matches!(op.kind, OpKind::Const(_))),
            "single-edge mutated indirect const must not rematerialize in join block: {:?}",
            func.blocks[RBlockId(1)].plain_ops
        );
        assert_eq!(func.blocks[RBlockId(1)].params.len(), 1);
    }

    // Case 2: two-edge merge of two distinct mutated indirect `Const` ops with identical trees.
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let cond = b.param(I32, NO_ORIGIN);
        let lhs = b.block();
        let rhs = b.block();
        let join = b.block();
        let param = b.block_param(join, OPTION, NO_ORIGIN);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(0, lhs)],
                default: BlockTarget::bare(rhs),
            },
        );
        for bb in [lhs, rhs] {
            let init = b.op(bb, OpKind::Const(zero_tree.clone()), OPTION, NO_ORIGIN);
            let mut_ref = b.op(
                bb,
                OpKind::BorrowView {
                    root: Root::Value(init),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_REF_OPTION,
                NO_ORIGIN,
            );
            b.effect(
                bb,
                OpKind::Call {
                    callee: mutate_callee,
                    args: vec![mut_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                NO_ORIGIN,
            );
            b.terminate(bb, RTerm::Goto(BlockTarget::new(join, vec![init])));
        }
        b.terminate(join, RTerm::Return(Some(param)));
        let mut func = finished(b);
        func.sig.result = OPTION;
        func.verify(&types).expect("case 2 verifies");

        run(&mut func, &types);
        func.verify(&types).expect("case 2 verifies after DCE");
        let join_block = func.blocks.last().expect("join block");
        assert!(
            !join_block
                .all_ops()
                .any(|op| matches!(op.kind, OpKind::Const(_))),
            "two-edge mutated indirect const merge must not fold to a fresh Const: {:?}",
            join_block.plain_ops
        );
        assert_eq!(join_block.params.len(), 1);
    }
}

#[test]
fn const_fold_projects_const_arrays_slices_and_non_ptr_variants() {
    use crate::jir::types::PointerForm;

    const U64: TypeId = TypeId(40);
    const USIZE: TypeId = TypeId(41);
    const ARR_U64: TypeId = TypeId(42);
    const REF_ARR: TypeId = TypeId(43);
    const REF_U64: TypeId = TypeId(44);
    const SLICE_U64: TypeId = TypeId(45);
    const REF_SLICE: TypeId = TypeId(46);
    const MUT_REF_ARR: TypeId = TypeId(47);
    const REF_I32: TypeId = TypeId(48);

    let mut types = option_table();
    let mk_desc = |id: TypeId,
                   kind: TypeKind,
                   int: Option<IntFacts>,
                   pointer_form: Option<PointerForm>,
                   is_indirect: bool| {
        let shape = if let Some(int) = int {
            JsShape::Int(int)
        } else if let Some(pf) = pointer_form {
            JsShape::Pointer(pf)
        } else {
            JsShape::Plain
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect,
                needs_clone: is_indirect,
                shape,
                ..JsFacts::plain(id)
            },
        }
    };
    types.insert(mk_desc(
        U64,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W64,
        },
        Some(IntFacts {
            signed: false,
            width: mires_object::jir::types::IntWidth::W64,
        }),
        None,
        false,
    ));
    types.insert(mk_desc(
        USIZE,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        Some(IntFacts {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        None,
        false,
    ));
    types.insert(mk_desc(
        ARR_U64,
        TypeKind::Array {
            element: U64,
            length: 2,
        },
        None,
        None,
        true,
    ));
    types.insert(mk_desc(
        REF_ARR,
        TypeKind::Reference {
            pointee: ARR_U64,
            mutable: false,
        },
        None,
        Some(PointerForm::Thin),
        false,
    ));
    types.insert(mk_desc(
        MUT_REF_ARR,
        TypeKind::Reference {
            pointee: ARR_U64,
            mutable: true,
        },
        None,
        Some(PointerForm::Thin),
        false,
    ));
    types.insert(mk_desc(
        REF_U64,
        TypeKind::Reference {
            pointee: U64,
            mutable: false,
        },
        None,
        Some(PointerForm::Thin),
        false,
    ));
    types.insert(mk_desc(SLICE_U64, TypeKind::Slice(U64), None, None, true));
    types.insert(mk_desc(
        REF_SLICE,
        TypeKind::Reference {
            pointee: SLICE_U64,
            mutable: false,
        },
        None,
        Some(PointerForm::FatSlice),
        false,
    ));
    types.insert(mk_desc(
        REF_I32,
        TypeKind::Reference {
            pointee: I32,
            mutable: false,
        },
        None,
        Some(PointerForm::Thin),
        false,
    ));

    let k0 = ConstTree::Scalar {
        bits: 0x428a_2f98_d728_ae22,
        width: IntWidth::W64,
    };
    let k1 = ConstTree::Scalar {
        bits: 0x7137_4491_23ef_65cd,
        width: IntWidth::W64,
    };

    // 1. ConstantIndex + dynamic-const Index on immutable `ConstTree::Reference(Aggregate)` + `ConstTree::Slice`.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 910,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: vec![],
                result: U64,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let arr_ref = b.op(
            entry,
            OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Aggregate(vec![
                k0.clone(),
                k1.clone(),
            ])))),
            REF_ARR,
            NO_ORIGIN,
        );
        let idx1 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let elem_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(arr_ref),
                path: vec![Proj::Deref, Proj::Index(idx1)],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let loaded = b.op(entry, OpKind::Deref(elem_ref), U64, NO_ORIGIN);
        let slice_ref = b.op(
            entry,
            OpKind::Const(ConstTree::Slice(vec![k0.clone(), k1.clone()])),
            REF_SLICE,
            NO_ORIGIN,
        );
        let s_elem_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(slice_ref),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 1,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let loaded2 = b.op(entry, OpKind::Deref(s_elem_ref), U64, NO_ORIGIN);
        let sum = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: loaded,
                r: loaded2,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));
        let mut func = b.finish();
        run(&mut func, &types);
        let const_u64s: Vec<u128> = func.blocks[entry]
            .all_ops()
            .filter_map(|op| match &op.kind {
                OpKind::Const(ConstTree::Scalar {
                    bits,
                    width: IntWidth::W64,
                }) => Some(*bits),
                _ => None,
            })
            .collect();
        let expected_sum = 0x428a_2f98_d728_ae22u128 + 0x7137_4491_23ef_65cdu128;
        assert!(
            const_u64s.contains(&expected_sum),
            "expected constant array & slice element derefs to fold and sum to {expected_sum}: {const_u64s:?}"
        );
    }

    // 2. Non-pointer `ConstTree::Variant` (enum `Option::Some(77)`) still folds through `const_vals`!
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 911,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: vec![],
                result: I32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let ev = b.op(
            entry,
            OpKind::Const(ConstTree::Variant {
                variant: VariantIdx(1),
                fields: vec![ConstTree::Scalar {
                    bits: 77,
                    width: IntWidth::W32,
                }],
            }),
            OPTION,
            NO_ORIGIN,
        );
        let f_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(ev),
                path: vec![
                    Proj::Downcast { variant: 1 },
                    Proj::Field { field: 0, ty: I32 },
                ],
                mutable: false,
            },
            REF_I32,
            NO_ORIGIN,
        );
        let loaded = b.op(entry, OpKind::Deref(f_ref), I32, NO_ORIGIN);
        b.terminate(entry, RTerm::Return(Some(loaded)));
        let mut func = b.finish();
        run(&mut func, &types);
        assert!(
            func.blocks[entry].all_ops().any(|op| matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar {
                    bits: 77,
                    width: IntWidth::W32
                })
            )),
            "expected non-pointer ConstTree::Variant field borrow+deref to fold"
        );
    }

    // 3. Negative: mutably borrowed by-value `ConstTree::Aggregate` must NOT fold.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 912,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: vec![],
                result: U64,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let arr = b.op(
            entry,
            OpKind::Const(ConstTree::Aggregate(vec![k0, k1])),
            ARR_U64,
            NO_ORIGIN,
        );
        let mut_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: vec![],
                mutable: true,
            },
            MUT_REF_ARR,
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: 2,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![mut_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        let elem_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: vec![Proj::ConstantIndex {
                    offset: 0,
                    min_length: 1,
                    from_end: false,
                }],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let loaded = b.op(entry, OpKind::Deref(elem_ref), U64, NO_ORIGIN);
        b.terminate(entry, RTerm::Return(Some(loaded)));
        let mut func = b.finish();
        run(&mut func, &types);
        assert!(
            func.blocks[entry]
                .all_ops()
                .any(|op| matches!(op.kind, OpKind::Deref(_))),
            "mutably borrowed constant array must keep Deref"
        );
    }

    // 4. Negative (serde_json `round_downward_test` regression): `SetField` mutating a local
    //    `Const(Variant)` / `Const(Aggregate)` (even after `Move`) or an immutable borrow escaping
    //    to a `Call` (interior mutability `Cell::set`) must NEVER fold to the initial constant!
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 913,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: vec![],
                result: I32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let ev = b.op(
            entry,
            OpKind::Const(ConstTree::Variant {
                variant: VariantIdx(1),
                fields: vec![ConstTree::Scalar {
                    bits: 64,
                    width: IntWidth::W32,
                }],
            }),
            OPTION,
            NO_ORIGIN,
        );
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            I32,
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::SetField {
                base: ev,
                variant: Some(1),
                field: 0,
                v: one,
            },
            NO_ORIGIN,
        );
        let f_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(ev),
                path: vec![
                    Proj::Downcast { variant: 1 },
                    Proj::Field { field: 0, ty: I32 },
                ],
                mutable: false,
            },
            REF_I32,
            NO_ORIGIN,
        );
        let loaded = b.op(entry, OpKind::Deref(f_ref), I32, NO_ORIGIN);
        b.terminate(entry, RTerm::Return(Some(loaded)));
        let mut func = b.finish();
        run(&mut func, &types);
        assert!(
            !func.blocks[entry].all_ops().any(|op| matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar {
                    bits: 64,
                    width: IntWidth::W32
                })
            )) && func.blocks[entry]
                .all_ops()
                .any(|op| matches!(op.kind, OpKind::Deref(_))),
            "SetField-mutated constant struct/enum must NOT fold back to initial value 64"
        );
    }
}

#[test]
fn worklist_dead_op_sweep_cascades_deep_value_and_cell_chains_in_one_call() {
    let tbl = table();
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;

    // Dead cell chain: CellAlloc -> CellStore(deep_chain) -> unused CellLoad.
    let dead_cell = b.cell(I32, false, NO_ORIGIN);
    b.effect(entry, OpKind::CellAlloc(dead_cell), NO_ORIGIN);
    let mut cur = b.op(entry, constant(1), I32, NO_ORIGIN);
    for _ in 0..32 {
        cur = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: cur,
                r: cur,
                ty: I32,
            },
            I32,
            NO_ORIGIN,
        );
    }
    b.effect(
        entry,
        OpKind::CellStore {
            cell: dead_cell,
            v: cur,
        },
        NO_ORIGIN,
    );
    let _unused_load = b.op(entry, OpKind::CellLoad(dead_cell), I32, NO_ORIGIN);

    // Dead Nop call whose operand should also cascade.
    let nop_arg = b.op(entry, constant(99), I32, NO_ORIGIN);
    b.effect(
        entry,
        OpKind::Call {
            callee: RCallee::Nop,
            args: vec![nop_arg],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        NO_ORIGIN,
    );

    // Live return value stays intact.
    let ret = b.op(entry, constant(7), I32, NO_ORIGIN);
    b.terminate(entry, RTerm::Return(Some(ret)));
    let mut func = finished(b);
    func.verify(&tbl).expect("initial IR verifies");

    let mut scratch = super::DceScratch::default();
    assert!(
        FuncMut::track(&mut func, |fm| {
            cleanup::remove_dead_ops(fm, &tbl, None, None, &mut scratch)
        })
        .0
        .changed
    );
    cleanup::compact_values(&mut func);
    func.verify(&tbl).expect("swept IR verifies");
    assert_eq!(func.blocks[entry].plain_ops.len(), 1);
    assert!(matches!(
        func.blocks[entry].plain_ops[0].kind,
        OpKind::Const(ConstTree::Scalar {
            bits: 7,
            width: IntWidth::W32
        })
    ));
    assert_eq!(func.values.len(), 1);
    // Second sweep is a clean no-op.
    assert!(
        !FuncMut::track(&mut func, |fm| {
            cleanup::remove_dead_ops(fm, &tbl, None, None, &mut scratch)
        })
        .0
        .changed
    );
}

#[test]
fn const_fold_ptr_metadata_of_array_unsize_coercion() {
    use mires_object::jir::types::PointerForm;

    const USIZE: TypeId = TypeId(20);
    const ARR16: TypeId = TypeId(21);
    const REF_ARR16: TypeId = TypeId(22);
    const SLICE: TypeId = TypeId(23);
    const REF_SLICE: TypeId = TypeId(24);
    const RAW_SLICE: TypeId = TypeId(25);
    const BOOL: TypeId = TypeId(26);

    let mut tbl = table();
    let mk_js = |peeled, int: Option<IntFacts>, pf: Option<PointerForm>| {
        let shape = if let Some(int) = int {
            JsShape::Int(int)
        } else if let Some(pf) = pf {
            JsShape::Pointer(pf)
        } else {
            JsShape::Plain
        };
        JsFacts {
            shape,
            ..JsFacts::plain(peeled)
        }
    };
    tbl.insert(TypeDescriptor {
        id: USIZE,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js(
            USIZE,
            Some(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            None,
        ),
    });
    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: mk_js(BOOL, None, None),
    });
    tbl.insert(TypeDescriptor {
        id: ARR16,
        name: None,
        kind: TypeKind::Array {
            element: I32,
            length: 16,
        },
        layout: LayoutFacts::sized(64, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js(ARR16, None, None),
    });
    tbl.insert(TypeDescriptor {
        id: REF_ARR16,
        name: None,
        kind: TypeKind::Reference {
            pointee: ARR16,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js(REF_ARR16, None, Some(PointerForm::Thin)),
    });
    tbl.insert(TypeDescriptor {
        id: SLICE,
        name: None,
        kind: TypeKind::Slice(I32),
        layout: LayoutFacts::default(),
        js: mk_js(SLICE, None, None),
    });
    tbl.insert(TypeDescriptor {
        id: REF_SLICE,
        name: None,
        kind: TypeKind::Reference {
            pointee: SLICE,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js(REF_SLICE, None, Some(PointerForm::FatSlice)),
    });
    tbl.insert(TypeDescriptor {
        id: RAW_SLICE,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: SLICE,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js(RAW_SLICE, None, Some(PointerForm::FatSlice)),
    });

    // 1. Positive: `&[i32; 16] -> &[i32]` via PointerCoercion, reborrow `[Deref]`, PtrToPtr,
    //    and loop-invariant block parameter must fold `PtrMetadata` to `16` and fold `0 < 16`.
    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 777,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 2,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![REF_ARR16, BOOL],
            result: USIZE,
        },
    );
    let entry = FuncBuilder::ENTRY;
    let arr_ref = b.param(REF_ARR16, NO_ORIGIN);
    let cond = b.param(BOOL, NO_ORIGIN);
    let coerced = b.op(
        entry,
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: arr_ref,
            from: REF_ARR16,
            to: REF_SLICE,
        },
        REF_SLICE,
        NO_ORIGIN,
    );
    let reborrow = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(coerced),
            path: vec![Proj::Deref],
            mutable: false,
        },
        REF_SLICE,
        NO_ORIGIN,
    );
    let raw = b.op(
        entry,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: reborrow,
            from: REF_SLICE,
            to: RAW_SLICE,
        },
        RAW_SLICE,
        NO_ORIGIN,
    );
    let hdr = b.block();
    let exit = b.block();
    let loop_ptr = b.block_param(hdr, RAW_SLICE, NO_ORIGIN);
    b.terminate(entry, RTerm::Goto(BlockTarget::new(hdr, vec![raw])));

    let meta = b.op(
        hdr,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: loop_ptr,
            ty: RAW_SLICE,
        },
        USIZE,
        NO_ORIGIN,
    );
    let zero = b.op(
        hdr,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    let cmp = b.op(
        hdr,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: zero,
            r: meta,
            ty: USIZE,
        },
        BOOL,
        NO_ORIGIN,
    );
    b.terminate(
        hdr,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::new(1, BlockTarget::new(hdr, vec![loop_ptr]))],
            default: BlockTarget::new(exit, vec![meta, cmp]),
        },
    );
    let ret_len = b.block_param(exit, USIZE, NO_ORIGIN);
    let _ret_cmp = b.block_param(exit, BOOL, NO_ORIGIN);
    b.terminate(exit, RTerm::Return(Some(ret_len)));

    let mut func = finished(b);
    func.verify(&tbl).expect("initial IR verifies");
    let mut witnesses = Vec::new();
    assert!(run_with(
        &mut func,
        &tbl,
        &Options::default(),
        &mut witnesses
    ));
    func.verify(&tbl).expect("folded IR verifies");
    assert!(
        !func.blocks.iter().any(|blk| {
            blk.all_ops().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        ..
                    }
                )
            })
        }),
        "PtrMetadata of array-unsize coercion must fold away completely"
    );
    assert!(
        func.blocks.iter().any(|blk| {
            blk.all_ops().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 16,
                        width: IntWidth::W32
                    })
                )
            })
        }),
        "folded PtrMetadata must become constant 16"
    );

    // 2. Negative: opaque slice parameter `&[i32]` must NOT fold.
    let mut b2 = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 778,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![REF_SLICE],
            result: USIZE,
        },
    );
    let e2 = FuncBuilder::ENTRY;
    let opaque_slice = b2.param(REF_SLICE, NO_ORIGIN);
    let meta2 = b2.op(
        e2,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: opaque_slice,
            ty: REF_SLICE,
        },
        USIZE,
        NO_ORIGIN,
    );
    b2.terminate(e2, RTerm::Return(Some(meta2)));
    let mut func2 = finished(b2);
    assert!(
        !FuncMut::track(&mut func2, |fm| {
            const_fold::fold_array_unsize_ptr_metadata(fm, &tbl)
        })
        .0
    );
    assert!(func2.blocks[e2].plain_ops.iter().any(|op| matches!(
        op.kind,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            ..
        }
    )));
}

#[test]
fn fold_const_ref_derefs_folds_promoted_const_raw_ptr_offset_volatile_load_and_rejects_static() {
    use crate::jir::interns::Interns;
    use crate::jir::semantic::{GlobalReference, StaticRef};
    use crate::jir::types::PointerForm;
    use std::num::NonZeroU64;

    const UNIT: TypeId = TypeId(10);
    const U64: TypeId = TypeId(11);
    const USIZE: TypeId = TypeId(12);
    const U8: TypeId = TypeId(13);
    const ARR_U64_4: TypeId = TypeId(14);
    const SLICE_U64: TypeId = TypeId(15);
    const REF_ARR4: TypeId = TypeId(16);
    const REF_SLICE: TypeId = TypeId(17);
    const RAW_SLICE: TypeId = TypeId(18);
    const RAW_U64: TypeId = TypeId(19);
    const RAW_U8: TypeId = TypeId(20);
    const MUT_RAW_U64: TypeId = TypeId(21);
    const GUARD_STRUCT: TypeId = TypeId(22);

    let mut interns = Interns::new();
    let sym_volatile = interns.intern_str("volatile_load");
    let sym_read_copy = interns.intern_str("read_via_copy");
    let sym_offset = interns.intern_str("offset");
    let sym_forget = interns.intern_str("forget");
    let sym_static = interns.intern_str("STATIC_K64");
    let sym_guard = interns.intern_str("Guard");

    let mk_int = |id: TypeId, width: IntWidth, signed: bool| TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Integer { signed, width },
        layout: LayoutFacts::sized(
            u64::from(width.bytes()),
            NonZeroU64::new(u64::from(width.bytes())).unwrap(),
        ),
        js: JsFacts {
            shape: JsShape::Int(IntFacts { signed, width }),
            ..JsFacts::plain(id)
        },
    };
    interns.intern_type(TypeDescriptor {
        id: UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(UNIT),
    });
    interns.intern_type(mk_int(U64, IntWidth::W64, false));
    interns.intern_type(mk_int(USIZE, IntWidth::W32, false));
    interns.intern_type(mk_int(U8, IntWidth::W8, false));
    interns.intern_type(TypeDescriptor {
        id: ARR_U64_4,
        name: None,
        kind: TypeKind::Array {
            element: U64,
            length: 4,
        },
        layout: LayoutFacts::sized(32, NonZeroU64::new(8).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(ARR_U64_4)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: SLICE_U64,
        name: None,
        kind: TypeKind::Slice(U64),
        layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(8).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(SLICE_U64)
        },
    });
    for (id, kind, form) in [
        (
            REF_ARR4,
            TypeKind::Reference {
                pointee: ARR_U64_4,
                mutable: false,
            },
            PointerForm::Thin,
        ),
        (
            REF_SLICE,
            TypeKind::Reference {
                pointee: SLICE_U64,
                mutable: false,
            },
            PointerForm::FatSlice,
        ),
        (
            RAW_SLICE,
            TypeKind::RawPointer {
                pointee: SLICE_U64,
                mutable: false,
            },
            PointerForm::FatSlice,
        ),
        (
            RAW_U64,
            TypeKind::RawPointer {
                pointee: U64,
                mutable: false,
            },
            PointerForm::Thin,
        ),
        (
            RAW_U8,
            TypeKind::RawPointer {
                pointee: U8,
                mutable: false,
            },
            PointerForm::Thin,
        ),
        (
            MUT_RAW_U64,
            TypeKind::RawPointer {
                pointee: U64,
                mutable: true,
            },
            PointerForm::Thin,
        ),
    ] {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(form),
                ..JsFacts::plain(id)
            },
        });
    }
    interns.intern_type(TypeDescriptor {
        id: GUARD_STRUCT,
        name: Some(sym_guard),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 99,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: sym_guard,
                fields: IndexVec::from(vec![mires_object::jir::types::FieldDescriptor {
                    key: mires_object::jir::types::FieldKey::Index(0),
                    ty: USIZE,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(GUARD_STRUCT)
        },
    });

    let k64_elems = vec![
        ConstTree::Scalar {
            bits: 0x428a2f98d728ae22,
            width: IntWidth::W64,
        },
        ConstTree::Scalar {
            bits: 0x7137449123ef65cd,
            width: IntWidth::W64,
        },
        ConstTree::Scalar {
            bits: 0xb5c0fbcfec4d3b2f,
            width: IntWidth::W64,
        },
        ConstTree::Scalar {
            bits: 0xe9b5dba58189dbbc,
            width: IntWidth::W64,
        },
    ];

    // 1. Positive: promoted `&[u64; 4]` -> `&[u64]` -> `*const [u64]` -> `*const u64` ->
    //    `BinaryOp::Offset(2)` + `volatile_load`, and `Intrinsic("offset", 3)` + `read_via_copy`,
    //    plus dead `Guard` consumed only by `Intrinsic("forget")` swept completely!
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let k64_ref = b.op(
            entry,
            OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Aggregate(
                k64_elems.clone(),
            )))),
            REF_ARR4,
            NO_ORIGIN,
        );
        let slice_ref = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: k64_ref,
                from: REF_ARR4,
                to: REF_SLICE,
            },
            REF_SLICE,
            NO_ORIGIN,
        );
        let raw_slice = b.op(
            entry,
            OpKind::RawView {
                root: Root::Value(slice_ref),
                path: vec![Proj::Deref],
                mutable: false,
            },
            RAW_SLICE,
            NO_ORIGIN,
        );
        let base_ptr = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_slice,
                from: RAW_SLICE,
                to: RAW_U64,
            },
            RAW_U64,
            NO_ORIGIN,
        );
        let idx2 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let idx3 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 3,
                width: IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let ptr2 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: base_ptr,
                r: idx2,
                ty: RAW_U64,
            },
            RAW_U64,
            NO_ORIGIN,
        );
        let val2 = b.op(
            entry,
            OpKind::Intrinsic {
                name: sym_volatile,
                types: vec![U64],
                fallback: None,
                args: vec![ptr2],
                track_caller: CallerLocation::None,
            },
            U64,
            NO_ORIGIN,
        );
        let ptr3 = b.op(
            entry,
            OpKind::Intrinsic {
                name: sym_offset,
                types: vec![RAW_U64, USIZE],
                fallback: None,
                args: vec![base_ptr, idx3],
                track_caller: CallerLocation::None,
            },
            RAW_U64,
            NO_ORIGIN,
        );
        let val3 = b.op(
            entry,
            OpKind::Intrinsic {
                name: sym_read_copy,
                types: vec![U64],
                fallback: None,
                args: vec![ptr3],
                track_caller: CallerLocation::None,
            },
            U64,
            NO_ORIGIN,
        );
        // Dead guard wrapped around `idx2` and passed to `Intrinsic("forget")`.
        let guard = b.op(
            entry,
            OpKind::Aggregate {
                ty: GUARD_STRUCT,
                variant: 0,
                active_field: None,
                fields: vec![idx2],
            },
            GUARD_STRUCT,
            NO_ORIGIN,
        );
        let _forgot = b.op(
            entry,
            OpKind::Intrinsic {
                name: sym_forget,
                types: vec![GUARD_STRUCT],
                fallback: None,
                args: vec![guard],
                track_caller: CallerLocation::None,
            },
            UNIT,
            NO_ORIGIN,
        );
        let xor = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: val2,
                r: val3,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(Some(xor)));
        let mut func = b.finish();
        func.sig.result = U64;
        func.verify(&interns.types).expect("fixture verifies");

        let mut witnesses = Vec::new();
        assert!(run_with_interns(
            &mut func,
            &interns.types,
            &interns,
            &Options::default(),
            &mut witnesses,
        ));
        func.verify(&interns.types).expect("folded IR verifies");
        super::super::witness::check_closed(&witnesses, &interns.types).expect("witnesses check");

        // All volatile_load / read_via_copy / offset / forget / Guard ops are gone, and the XOR
        // folded all the way to a single u64 scalar constant!
        assert!(
            !func.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Intrinsic { .. } | OpKind::Aggregate { .. })),
            "promoted volatile_load/read_via_copy/forget/Guard must fold away: {:?}",
            func.blocks[entry].plain_ops
        );
        let expected_xor = 0xb5c0fbcfec4d3b2fu128 ^ 0xe9b5dba58189dbbcu128;
        assert!(
            func.blocks[entry].plain_ops.iter().any(|op| matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar {
                    bits,
                    width: IntWidth::W64
                }) if bits == expected_xor
            )),
            "expected folded constant {expected_xor:#x}, got {:?}",
            func.blocks[entry].plain_ops
        );
    }

    // 2. Negative: static/global pointer, cross-type cast (`*const [u64] -> *const u8`), and
    //    mutable cast (`*mut u64`) must NEVER fold.
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let static_ptr = b.op(
            entry,
            OpKind::Const(ConstTree::Global {
                target: GlobalReference::Static(StaticRef {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 55,
                    },
                    link_name: sym_static,
                }),
                offset: 0,
            }),
            RAW_U64,
            NO_ORIGIN,
        );
        let static_load = b.op(
            entry,
            OpKind::Intrinsic {
                name: sym_volatile,
                types: vec![U64],
                fallback: None,
                args: vec![static_ptr],
                track_caller: CallerLocation::None,
            },
            U64,
            NO_ORIGIN,
        );
        let k64_ref = b.op(
            entry,
            OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Aggregate(
                k64_elems,
            )))),
            REF_ARR4,
            NO_ORIGIN,
        );
        let raw_arr = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: k64_ref,
                from: REF_ARR4,
                to: RAW_U8,
            },
            RAW_U8,
            NO_ORIGIN,
        );
        let _cross_byte = b.op(
            entry,
            OpKind::Intrinsic {
                name: sym_volatile,
                types: vec![U8],
                fallback: None,
                args: vec![raw_arr],
                track_caller: CallerLocation::None,
            },
            U8,
            NO_ORIGIN,
        );
        let mut_ptr = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: k64_ref,
                from: REF_ARR4,
                to: MUT_RAW_U64,
            },
            MUT_RAW_U64,
            NO_ORIGIN,
        );
        let _mut_load = b.op(
            entry,
            OpKind::Intrinsic {
                name: sym_volatile,
                types: vec![U64],
                fallback: None,
                args: vec![mut_ptr],
                track_caller: CallerLocation::None,
            },
            U64,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(Some(static_load)));
        let mut func = b.finish();
        func.sig.result = U64;
        func.verify(&interns.types)
            .expect("negative fixture verifies");

        assert!(
            !FuncMut::track(&mut func, |fm| {
                const_fold::fold_const_ref_derefs(fm, &interns.types, Some(&interns))
            })
            .0,
            "static/cross-type/mutable raw pointer reads must never fold"
        );
    }
}

#[test]
fn fold_imm_byte_slice_str_roundtrips_rewrites_shared_and_rejects_mutable_or_raw() {
    let mut tbl = table();
    let mk_item = |n: u64| ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: n,
        },
        instantiation: 0,
    };
    let u8_ty = TypeId(40);
    let slice_u8 = TypeId(41);
    let ref_slice_u8 = TypeId(42);
    let mut_ref_slice_u8 = TypeId(43);
    let raw_slice_u8 = TypeId(44);
    let str_ty = TypeId(45);
    let ref_str = TypeId(46);
    let mut_ref_str = TypeId(47);
    let raw_str = TypeId(48);

    let mk = |id: TypeId, kind: TypeKind, size: u64| {
        let shape = match kind {
            TypeKind::Integer { signed, width } => JsShape::Int(IntFacts { signed, width }),
            _ => JsShape::Plain,
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap()),
            js: JsFacts {
                shape,
                ..JsFacts::plain(id)
            },
        }
    };
    tbl.insert(mk(
        u8_ty,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
    ));
    tbl.insert(mk(slice_u8, TypeKind::Slice(u8_ty), 0));
    tbl.insert(mk(str_ty, TypeKind::Str, 0));
    tbl.insert(mk(
        ref_slice_u8,
        TypeKind::Reference {
            pointee: slice_u8,
            mutable: false,
        },
        8,
    ));
    tbl.insert(mk(
        mut_ref_slice_u8,
        TypeKind::Reference {
            pointee: slice_u8,
            mutable: true,
        },
        8,
    ));
    tbl.insert(mk(
        raw_slice_u8,
        TypeKind::RawPointer {
            pointee: slice_u8,
            mutable: false,
        },
        8,
    ));
    tbl.insert(mk(
        ref_str,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        8,
    ));
    tbl.insert(mk(
        mut_ref_str,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: true,
        },
        8,
    ));
    tbl.insert(mk(
        raw_str,
        TypeKind::RawPointer {
            pointee: str_ty,
            mutable: false,
        },
        8,
    ));

    // Positive: immutable `&[u8] -> &str -> {PtrMetadata, &[u8]}` eliminates the `&str` cast.
    let mut b = FuncBuilder::new(
        mk_item(1),
        Signature {
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![ref_slice_u8],
            result: I32,
        },
    );
    let e = FuncBuilder::ENTRY;
    let raw = b.param(ref_slice_u8, NO_ORIGIN);
    let s = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: raw,
            from: ref_slice_u8,
            to: ref_str,
        },
        ref_str,
        NO_ORIGIN,
    );
    let len1 = b.op(
        e,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: s,
            ty: ref_str,
        },
        I32,
        NO_ORIGIN,
    );
    let back = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: s,
            from: ref_str,
            to: ref_slice_u8,
        },
        ref_slice_u8,
        NO_ORIGIN,
    );
    let len2 = b.op(
        e,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: back,
            ty: ref_slice_u8,
        },
        I32,
        NO_ORIGIN,
    );
    let sum = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: len1,
            r: len2,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(sum)));
    let mut func = b.finish();
    func.verify(&tbl).expect("positive fixture verifies");
    assert!(
        run(&mut func, &tbl),
        "expected DCE to fold &[u8] -> &str round-trip"
    );
    func.verify(&tbl).expect("folded positive fixture verifies");
    assert!(
        !func
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .any(|op| matches!(op.kind, OpKind::Cast { .. })),
        "intermediate &str casts must be eliminated completely"
    );

    // Negative: mutable `&mut [u8] -> &mut str` and raw `*const [u8] -> *const str` must NOT fold.
    for (src_ty, dst_ty) in [(mut_ref_slice_u8, mut_ref_str), (raw_slice_u8, raw_str)] {
        let mut bn = FuncBuilder::new(
            mk_item(2),
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![src_ty],
                result: I32,
            },
        );
        let en = FuncBuilder::ENTRY;
        let p = bn.param(src_ty, NO_ORIGIN);
        let cast = bn.op(
            en,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p,
                from: src_ty,
                to: dst_ty,
            },
            dst_ty,
            NO_ORIGIN,
        );
        let meta = bn.op(
            en,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: cast,
                ty: dst_ty,
            },
            I32,
            NO_ORIGIN,
        );
        bn.terminate(en, RTerm::Return(Some(meta)));
        let mut neg = bn.finish();
        neg.verify(&tbl).expect("negative fixture verifies");
        assert!(
            !FuncMut::track(&mut neg, |fm| {
                const_fold::fold_imm_byte_slice_str_roundtrips(fm, &tbl)
            })
            .0,
            "mutable/raw slice->str cast must never fold"
        );
    }
}

#[test]
fn sweeps_dead_pure_intrinsics_and_preserves_impure_or_zombie_intrinsics() {
    let mut interns = Interns::new();
    let s_transmute = interns.intern_str("transmute");
    let s_agg_raw = interns.intern_str("aggregate_raw_ptr");
    let s_offset = interns.intern_str("offset");
    let s_unchecked_sub = interns.intern_str("unchecked_sub");
    let s_ptr_mask = interns.intern_str("ptr_mask");
    let s_ptr_metadata = interns.intern_str("ptr_metadata");
    let s_black_box = interns.intern_str("black_box");
    let s_assume = interns.intern_str("assume");
    let s_exact_div = interns.intern_str("exact_div");
    let s_read_via_copy = interns.intern_str("read_via_copy");

    let mut tbl = table();
    const BOOL: TypeId = TypeId(10);
    const U8: TypeId = TypeId(11);
    const USIZE: TypeId = TypeId(12);
    const SLICE_U8: TypeId = TypeId(13);
    const STR_TY: TypeId = TypeId(14);
    const RAW_U8: TypeId = TypeId(15);
    const RAW_SLICE_U8: TypeId = TypeId(16);
    const REF_SLICE_U8: TypeId = TypeId(17);
    const REF_STR: TypeId = TypeId(18);
    const NONNULL_U8: TypeId = TypeId(19);
    let sized = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap());
    let mk_js = |int: Option<IntFacts>, peeled: TypeId| JsFacts {
        shape: int.map_or(JsShape::Plain, JsShape::Int),
        ..JsFacts::plain(peeled)
    };
    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: mk_js(None, BOOL),
    });
    tbl.insert(TypeDescriptor {
        id: U8,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: mk_js(
            Some(IntFacts {
                signed: false,
                width: mires_object::jir::types::IntWidth::W8,
            }),
            U8,
        ),
    });
    tbl.insert(TypeDescriptor {
        id: USIZE,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: sized,
        js: mk_js(
            Some(IntFacts {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
        ),
    });
    tbl.insert(TypeDescriptor {
        id: SLICE_U8,
        name: None,
        kind: TypeKind::Slice(U8),
        layout: LayoutFacts::default(),
        js: mk_js(None, SLICE_U8),
    });
    tbl.insert(TypeDescriptor {
        id: STR_TY,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::default(),
        js: mk_js(None, STR_TY),
    });
    tbl.insert(TypeDescriptor {
        id: RAW_U8,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: U8,
            mutable: false,
        },
        layout: sized,
        js: mk_js(None, RAW_U8),
    });
    tbl.insert(TypeDescriptor {
        id: RAW_SLICE_U8,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: SLICE_U8,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js(None, RAW_SLICE_U8),
    });
    tbl.insert(TypeDescriptor {
        id: REF_SLICE_U8,
        name: None,
        kind: TypeKind::Reference {
            pointee: SLICE_U8,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js(None, REF_SLICE_U8),
    });
    tbl.insert(TypeDescriptor {
        id: REF_STR,
        name: None,
        kind: TypeKind::Reference {
            pointee: STR_TY,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js(None, REF_STR),
    });
    // Transparent wrapper like `core::ptr::NonNull<u8>` whose `peeled` is `*const u8`.
    tbl.insert(TypeDescriptor {
        id: NONNULL_U8,
        name: None,
        kind: TypeKind::Tuple(vec![RAW_U8]),
        layout: sized,
        js: mk_js(None, RAW_U8),
    });

    // 1. Positive: dead `Arguments::as_statically_known_str` pattern + pure pointer/int intrinsics
    //    are swept completely, collapsing the dead branch.
    let mk_item = |local_hash: u64| ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash,
        },
        instantiation: 0,
    };
    let mut b = FuncBuilder::new(
        mk_item(77),
        Signature {
            abi: AbiSignature {
                parameters: 2,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![NONNULL_U8, USIZE],
            result: USIZE,
        },
    );
    let entry = FuncBuilder::ENTRY;
    let args_ptr = b.param(NONNULL_U8, NO_ORIGIN);
    let n = b.param(USIZE, NO_ORIGIN);
    let bits = b.op(
        entry,
        OpKind::Intrinsic {
            name: s_transmute,
            args: vec![args_ptr],
            types: vec![NONNULL_U8, USIZE],
            fallback: None,
            track_caller: CallerLocation::None,
        },
        USIZE,
        NO_ORIGIN,
    );
    let one = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    let masked_ptr = b.op(
        entry,
        OpKind::Intrinsic {
            name: s_ptr_mask,
            args: vec![args_ptr, one],
            types: vec![NONNULL_U8],
            fallback: None,
            track_caller: CallerLocation::None,
        },
        NONNULL_U8,
        NO_ORIGIN,
    );
    let off_ptr = b.op(
        entry,
        OpKind::Intrinsic {
            name: s_offset,
            args: vec![masked_ptr, one],
            types: vec![NONNULL_U8],
            fallback: None,
            track_caller: CallerLocation::None,
        },
        NONNULL_U8,
        NO_ORIGIN,
    );
    let rem = b.op(
        entry,
        OpKind::Intrinsic {
            name: s_unchecked_sub,
            args: vec![n, one],
            types: vec![USIZE],
            fallback: None,
            track_caller: CallerLocation::None,
        },
        USIZE,
        NO_ORIGIN,
    );
    let raw_slice = b.op(
        entry,
        OpKind::Intrinsic {
            name: s_agg_raw,
            args: vec![off_ptr, rem],
            types: vec![RAW_SLICE_U8],
            fallback: None,
            track_caller: CallerLocation::None,
        },
        RAW_SLICE_U8,
        NO_ORIGIN,
    );
    let _dead_meta = b.op(
        entry,
        OpKind::Intrinsic {
            name: s_ptr_metadata,
            args: vec![raw_slice],
            types: vec![RAW_SLICE_U8],
            fallback: None,
            track_caller: CallerLocation::None,
        },
        USIZE,
        NO_ORIGIN,
    );
    let slice_ref = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(raw_slice),
            path: vec![Proj::Deref],
            mutable: false,
        },
        REF_SLICE_U8,
        NO_ORIGIN,
    );
    let _dead_str = b.op(
        entry,
        OpKind::Intrinsic {
            name: s_transmute,
            args: vec![slice_ref],
            types: vec![REF_SLICE_U8, REF_STR],
            fallback: None,
            track_caller: CallerLocation::None,
        },
        REF_STR,
        NO_ORIGIN,
    );
    let _dead_bit = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l: bits,
            r: one,
            ty: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );
    b.terminate(entry, RTerm::Return(Some(n)));
    let mut pos = b.finish();
    pos.verify(&tbl).expect("pos verifies");
    let mut w = Vec::new();
    assert!(run_with_interns(
        &mut pos,
        &tbl,
        &interns,
        &Options::default(),
        &mut w,
    ));
    pos.verify(&tbl).expect("pos post-dce verifies");
    assert!(
        !pos.blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .any(|op| matches!(op.kind, OpKind::Intrinsic { .. })),
        "all dead pure intrinsics should be swept"
    );

    // 2. Negative: impure, trapping, or non-guaranteed-non-zombie intrinsics MUST stay.
    let mut bn = FuncBuilder::new(
        mk_item(78),
        Signature {
            abi: AbiSignature {
                parameters: 3,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![RAW_U8, RAW_SLICE_U8, USIZE],
            result: USIZE,
        },
    );
    let en = FuncBuilder::ENTRY;
    let ptr_u8 = bn.param(RAW_U8, NO_ORIGIN);
    let wide_ptr = bn.param(RAW_SLICE_U8, NO_ORIGIN);
    let x = bn.param(USIZE, NO_ORIGIN);
    let c2 = bn.op(
        en,
        OpKind::Const(ConstTree::Scalar {
            bits: 2,
            width: IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    let cond = bn.op(
        en,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W8,
        }),
        BOOL,
        NO_ORIGIN,
    );
    let _bb = bn.op(
        en,
        OpKind::Intrinsic {
            name: s_black_box,
            args: vec![x],
            types: vec![USIZE],
            fallback: None,
            track_caller: CallerLocation::None,
        },
        USIZE,
        NO_ORIGIN,
    );
    let _as = bn.op(
        en,
        OpKind::Intrinsic {
            name: s_assume,
            args: vec![cond],
            types: Vec::new(),
            fallback: None,
            track_caller: CallerLocation::None,
        },
        USIZE,
        NO_ORIGIN,
    );
    let _ed = bn.op(
        en,
        OpKind::Intrinsic {
            name: s_exact_div,
            args: vec![x, c2],
            types: vec![USIZE],
            fallback: None,
            track_caller: CallerLocation::None,
        },
        USIZE,
        NO_ORIGIN,
    );
    let _rd = bn.op(
        en,
        OpKind::Intrinsic {
            name: s_read_via_copy,
            args: vec![ptr_u8],
            types: vec![U8],
            fallback: None,
            track_caller: CallerLocation::None,
        },
        U8,
        NO_ORIGIN,
    );
    let _bad_agg = bn.op(
        en,
        OpKind::Intrinsic {
            name: s_agg_raw,
            args: vec![ptr_u8, x],
            types: vec![USIZE],
            fallback: None,
            track_caller: CallerLocation::None,
        },
        USIZE,
        NO_ORIGIN,
    );
    let _bad_tx = bn.op(
        en,
        OpKind::Intrinsic {
            name: s_transmute,
            args: vec![wide_ptr],
            types: vec![RAW_SLICE_U8, USIZE],
            fallback: None,
            track_caller: CallerLocation::None,
        },
        USIZE,
        NO_ORIGIN,
    );
    bn.terminate(en, RTerm::Return(Some(x)));
    let mut neg = bn.finish();
    neg.verify(&tbl).expect("neg verifies");
    let mut wn = Vec::new();
    assert!(
        !run_with_interns(&mut neg, &tbl, &interns, &Options::default(), &mut wn),
        "impure/trapping/zombie intrinsics must NOT be swept"
    );
    let remaining = neg.blocks[en]
        .plain_ops
        .iter()
        .filter(|op| matches!(op.kind, OpKind::Intrinsic { .. }))
        .count();
    assert_eq!(remaining, 6);
}

#[test]
fn same_block_cell_field_forwarding_folds_pre_mutation_flags_and_stops_at_mut_borrow() {
    use crate::jir::types::{FieldDescriptor, FieldKey};

    const U32: TypeId = TypeId(10);
    const OPTS: TypeId = TypeId(11);
    const FMT: TypeId = TypeId(12);
    const REF_MUT_FMT: TypeId = TypeId(13);
    const BOOL: TypeId = TypeId(14);
    const UNIT: TypeId = TypeId(15);

    let mut interns = Interns::new();
    let k_flags = FieldKey::Name(interns.intern_str("flags"));
    let k_options = FieldKey::Name(interns.intern_str("options"));
    let s_opts = interns.intern_str("FormattingOptions");
    let s_fmt = interns.intern_str("Formatter");
    let mut tbl = TypeTable::new();
    let mk_js = |id: TypeId, is_indirect: bool| JsFacts {
        is_indirect,
        ..JsFacts::plain(id)
    };
    let mut u32_js = mk_js(U32, false);
    u32_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    tbl.insert(TypeDescriptor {
        id: U32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::unknown(true),
        js: u32_js,
    });
    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::unknown(true),
        js: mk_js(BOOL, false),
    });
    tbl.insert(TypeDescriptor {
        id: UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::unknown(true),
        js: mk_js(UNIT, false),
    });
    tbl.insert(TypeDescriptor {
        id: OPTS,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 500,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_opts,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: k_flags,
                    ty: U32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::unknown(true),
        js: mk_js(OPTS, true),
    });
    tbl.insert(TypeDescriptor {
        id: FMT,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 501,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_fmt,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: k_options,
                    ty: OPTS,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::unknown(true),
        js: mk_js(FMT, true),
    });
    tbl.insert(TypeDescriptor {
        id: REF_MUT_FMT,
        name: None,
        kind: TypeKind::Reference {
            pointee: FMT,
            mutable: true,
        },
        layout: LayoutFacts::unknown(true),
        js: mk_js(REF_MUT_FMT, false),
    });

    let callee_sym = interns.intern_str("mutate_fmt");
    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 502,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature::default(),
            arguments: Vec::new(),
            result: U32,
        },
    );
    let e = FuncBuilder::ENTRY;
    let c = b.cell(FMT, false, NO_ORIGIN);
    b.effect(e, OpKind::CellAlloc(c), NO_ORIGIN);
    let c_flags = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0x6000_0020,
            width: IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    let opts_val = b.op(
        e,
        OpKind::Aggregate {
            ty: OPTS,
            variant: 0,
            fields: vec![c_flags],
            active_field: None,
        },
        OPTS,
        NO_ORIGIN,
    );
    let fmt_val = b.op(
        e,
        OpKind::Aggregate {
            ty: FMT,
            variant: 0,
            fields: vec![opts_val],
            active_field: None,
        },
        FMT,
        NO_ORIGIN,
    );
    b.effect(
        e,
        OpKind::CellStore {
            cell: c,
            v: fmt_val,
        },
        NO_ORIGIN,
    );
    // Read before mutable borrow: MUST fold to 0x6000_0020.
    let loaded_before = b.op(e, OpKind::CellLoad(c), FMT, NO_ORIGIN);
    let opts_before = b.op(
        e,
        OpKind::Field {
            base: loaded_before,
            variant: None,
            field: 0,
        },
        OPTS,
        NO_ORIGIN,
    );
    let flags_before = b.op(
        e,
        OpKind::Field {
            base: opts_before,
            variant: None,
            field: 0,
        },
        U32,
        NO_ORIGIN,
    );
    let mut_ref = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Cell(c),
            path: Vec::new(),
            mutable: true,
        },
        REF_MUT_FMT,
        NO_ORIGIN,
    );
    let _call = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 503,
                    },
                    instantiation: 0,
                },
                link_name: callee_sym,
            },
            semantic: CallSemantic::Ordinary,
            args: vec![mut_ref],
            track_caller: CallerLocation::NotTracked,
        },
        UNIT,
        NO_ORIGIN,
    );
    // Read after mutable borrow: MUST NOT fold.
    let loaded_after = b.op(e, OpKind::CellLoad(c), FMT, NO_ORIGIN);
    let opts_after = b.op(
        e,
        OpKind::Field {
            base: loaded_after,
            variant: None,
            field: 0,
        },
        OPTS,
        NO_ORIGIN,
    );
    let flags_after = b.op(
        e,
        OpKind::Field {
            base: opts_after,
            variant: None,
            field: 0,
        },
        U32,
        NO_ORIGIN,
    );
    let sum = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: flags_before,
            r: flags_after,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(sum)));
    let mut func = b.finish();
    func.verify(&tbl).expect("func verifies");

    assert!(
        FuncMut::track(&mut func, |fm| {
            copy_elide::forward_same_block_cell_field_loads(fm, &tbl)
        })
        .0
    );
    func.verify(&tbl).expect("forwarded func verifies");

    let before_op = func.blocks[e]
        .plain_ops
        .iter()
        .find(|op| op.result == Some(flags_before))
        .expect("flags_before op");
    assert!(
        matches!(
            before_op.kind,
            OpKind::Const(ConstTree::Scalar {
                bits: 0x6000_0020,
                width: IntWidth::W32
            })
        ),
        "pre-mutation cell field read must fold to constant, got {:?}",
        before_op.kind
    );
    let after_op = func.blocks[e]
        .plain_ops
        .iter()
        .find(|op| op.result == Some(flags_after))
        .expect("flags_after op");
    assert!(
        matches!(after_op.kind, OpKind::Field { .. }),
        "post-mutation cell field read must NOT fold, got {:?}",
        after_op.kind
    );
}

#[test]
fn dominating_discriminant_folds_loop_invariant_default_arm_and_rejects_clobber() {
    use crate::jir::types::{FieldDescriptor, FieldKey, VariantDescriptor, WireEnumRepr};

    const U8: TypeId = TypeId(20);
    const U32: TypeId = TypeId(21);
    const PAYLOAD: TypeId = TypeId(22);
    const ENUM_TY: TypeId = TypeId(23);
    const OUTER: TypeId = TypeId(24);
    const REF_MUT_OUTER: TypeId = TypeId(25);
    const REF_MUT_U32: TypeId = TypeId(26);
    const REF_MUT_ENUM: TypeId = TypeId(27);

    let mut interns = Interns::new();
    let v0_name = interns.intern_str("Empty");
    let v1_name = interns.intern_str("OneByte");
    let v2_name = interns.intern_str("TwoWay");
    let k_pos = FieldKey::Name(interns.intern_str("pos"));
    let k_payload = FieldKey::Name(interns.intern_str("_0"));
    let k_searcher = FieldKey::Name(interns.intern_str("searcher"));
    let s_payload = interns.intern_str("EmptyNeedle");
    let s_outer = interns.intern_str("StrSearcher");

    let mut tbl = TypeTable::new();
    let mk_js = |id: TypeId, is_indirect: bool| JsFacts {
        is_indirect,
        ..JsFacts::plain(id)
    };
    let mut u8_js = mk_js(U8, false);
    u8_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W8,
    });
    tbl.insert(TypeDescriptor {
        id: U8,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: LayoutFacts::unknown(true),
        js: u8_js,
    });
    let mut u32_js = mk_js(U32, false);
    u32_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    tbl.insert(TypeDescriptor {
        id: U32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::unknown(true),
        js: u32_js,
    });
    tbl.insert(TypeDescriptor {
        id: PAYLOAD,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 600,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_payload,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: k_pos,
                    ty: U32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::unknown(true),
        js: mk_js(PAYLOAD, true),
    });
    let mut enum_js = mk_js(ENUM_TY, true);
    enum_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    tbl.insert(TypeDescriptor {
        id: ENUM_TY,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 601,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: v0_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: k_payload,
                            ty: PAYLOAD,
                            offset: 0,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: v1_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: k_payload,
                            ty: U32,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                    VariantDescriptor {
                        name: v2_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: k_payload,
                            ty: U32,
                            offset: 0,
                        }]),
                        logical_discr: 2,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::unknown(true),
        js: enum_js,
    });
    tbl.insert(TypeDescriptor {
        id: OUTER,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 602,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_outer,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: k_searcher,
                    ty: ENUM_TY,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::unknown(true),
        js: mk_js(OUTER, true),
    });
    tbl.insert(TypeDescriptor {
        id: REF_MUT_OUTER,
        name: None,
        kind: TypeKind::Reference {
            pointee: OUTER,
            mutable: true,
        },
        layout: LayoutFacts::unknown(true),
        js: mk_js(REF_MUT_OUTER, false),
    });
    tbl.insert(TypeDescriptor {
        id: REF_MUT_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: true,
        },
        layout: LayoutFacts::unknown(true),
        js: mk_js(REF_MUT_U32, false),
    });
    tbl.insert(TypeDescriptor {
        id: REF_MUT_ENUM,
        name: None,
        kind: TypeKind::Reference {
            pointee: ENUM_TY,
            mutable: true,
        },
        layout: LayoutFacts::unknown(true),
        js: mk_js(REF_MUT_ENUM, false),
    });

    let build = |clobber_enum: bool| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 603,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![REF_MUT_OUTER],
                result: U32,
            },
        );
        let e = FuncBuilder::ENTRY;
        let p = b.param(REF_MUT_OUTER, NO_ORIGIN);
        let d0_outer = b.op(e, OpKind::Deref(p), OUTER, NO_ORIGIN);
        let d0_enum = b.op(
            e,
            OpKind::Field {
                base: d0_outer,
                variant: None,
                field: 0,
            },
            ENUM_TY,
            NO_ORIGIN,
        );
        let discr_outer = b.op(e, OpKind::Discriminant(d0_enum), U8, NO_ORIGIN);

        let b_one = b.block();
        let b_two = b.block();
        let b_loop = b.block();
        let b_inner0 = b.block();
        let b_inner_other = b.block();
        let b_exit = b.block();

        let r1 = b.op(
            b_one,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        b.terminate(b_one, RTerm::Return(Some(r1)));
        let r2 = b.op(
            b_two,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        b.terminate(b_two, RTerm::Return(Some(r2)));

        // Default arm (only remaining variant is 0): loop re-switching on `p.searcher`.
        let d1_outer = b.op(b_loop, OpKind::Deref(p), OUTER, NO_ORIGIN);
        let d1_enum = b.op(
            b_loop,
            OpKind::Field {
                base: d1_outer,
                variant: None,
                field: 0,
            },
            ENUM_TY,
            NO_ORIGIN,
        );
        let discr_inner = b.op(b_loop, OpKind::Discriminant(d1_enum), U8, NO_ORIGIN);
        b.terminate(
            b_loop,
            RTerm::Switch {
                scrut: discr_inner,
                scrut_ty: U8,
                cases: vec![SwitchCase::bare(0, b_inner0)],
                default: BlockTarget::bare(b_inner_other),
            },
        );

        let c7 = b.op(
            b_inner0,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        if clobber_enum {
            // Overwrite the whole enum: MUST block folding!
            let enum_ref = b.op(
                b_inner0,
                OpKind::BorrowView {
                    root: Root::Value(p),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: ENUM_TY,
                        },
                    ],
                    mutable: true,
                },
                REF_MUT_ENUM,
                NO_ORIGIN,
            );
            let new_enum = b.op(
                b_inner0,
                OpKind::Aggregate {
                    ty: ENUM_TY,
                    variant: 1,
                    fields: vec![c7],
                    active_field: None,
                },
                ENUM_TY,
                NO_ORIGIN,
            );
            b.effect(
                b_inner0,
                OpKind::StoreThrough {
                    ptr: enum_ref,
                    v: new_enum,
                },
                NO_ORIGIN,
            );
        } else {
            // Mutate only a field inside variant 0 (`Downcast(0).0.pos`): safe!
            let pos_ref = b.op(
                b_inner0,
                OpKind::BorrowView {
                    root: Root::Value(p),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: ENUM_TY,
                        },
                        Proj::Downcast { variant: 0 },
                        Proj::Field {
                            field: 0,
                            ty: PAYLOAD,
                        },
                        Proj::Field { field: 0, ty: U32 },
                    ],
                    mutable: true,
                },
                REF_MUT_U32,
                NO_ORIGIN,
            );
            b.effect(
                b_inner0,
                OpKind::StoreThrough {
                    ptr: pos_ref,
                    v: c7,
                },
                NO_ORIGIN,
            );
        }
        // Loop back to `b_loop` or exit based on a runtime-like discriminant check.
        b.terminate(
            b_inner0,
            RTerm::Switch {
                scrut: c7,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, b_exit)],
                default: BlockTarget::bare(b_loop),
            },
        );

        let r99 = b.op(
            b_inner_other,
            OpKind::Const(ConstTree::Scalar {
                bits: 99,
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        b.terminate(b_inner_other, RTerm::Return(Some(r99)));

        let r0 = b.op(
            b_exit,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        b.terminate(b_exit, RTerm::Return(Some(r0)));

        b.terminate(
            e,
            RTerm::Switch {
                scrut: discr_outer,
                scrut_ty: U8,
                cases: vec![SwitchCase::bare(1, b_one), SwitchCase::bare(2, b_two)],
                default: BlockTarget::bare(b_loop),
            },
        );
        b.finish()
    };

    // Positive: mutating only inside `Downcast(0)` preserves `TAG == 0`; inner switch folds and
    // deletes `b_inner_other` (`99`).
    let mut f_ok = build(false);
    f_ok.verify(&tbl).expect("f_ok verifies");
    assert!(run(&mut f_ok, &tbl));
    f_ok.verify(&tbl).expect("folded f_ok verifies");
    let has_99 = f_ok.blocks.iter().any(|blk| {
        blk.plain_ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar {
                    bits: 99,
                    width: IntWidth::W32
                })
            )
        })
    });
    assert!(
        !has_99,
        "unreachable inner switch arm (`99`) must be pruned by dominating discriminant fold"
    );

    // Negative: overwriting `p.searcher` inside the loop MUST preserve `b_inner_other` (`99`).
    let mut f_clobber = build(true);
    f_clobber.verify(&tbl).expect("f_clobber verifies");
    let _ = run(&mut f_clobber, &tbl);
    f_clobber.verify(&tbl).expect("f_clobber verifies");
    let still_has_99 = f_clobber.blocks.iter().any(|blk| {
        blk.plain_ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar {
                    bits: 99,
                    width: IntWidth::W32
                })
            )
        })
    });
    assert!(
        still_has_99,
        "clobbering `p.searcher` must block dominating discriminant fold and keep arm `99`"
    );
}

#[test]
fn dominating_int_tag_value_and_switch_value_fold() {
    use mires_object::jir::types::{
        AdtKind, EnumTagLayout, FieldDescriptor, FieldKey, LayoutFacts, PointerForm,
        SpecializedEnumRepr, TypeDescriptor, TypeKind, TypeTable, VariantDescriptor, WireEnumRepr,
    };

    const U32_T: TypeId = TypeId(10_499);
    const ENUM_TY: TypeId = TypeId(10_500);
    const REF_U32: TypeId = TypeId(10_501);
    const DISCR_I32: TypeId = TypeId(10_502);

    let mk_js = |id: TypeId, is_indirect: bool| JsFacts {
        is_indirect,
        ..JsFacts::plain(id)
    };
    let mut tbl = TypeTable::new();
    let mut u32_js = mk_js(U32_T, false);
    u32_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    tbl.insert(TypeDescriptor {
        id: U32_T,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: u32_js,
    });
    let mut discr_js = mk_js(DISCR_I32, false);
    discr_js.shape = JsShape::Int(IntFacts {
        signed: true,
        width: IntWidth::W32,
    });
    tbl.insert(TypeDescriptor {
        id: DISCR_I32,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: discr_js,
    });
    let mut enum_js = mk_js(ENUM_TY, true);
    enum_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    tbl.insert(TypeDescriptor {
        id: ENUM_TY,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 10_500,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: StrId(2),
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32_T,
                            offset: 4,
                        }]),
                    },
                    VariantDescriptor {
                        name: StrId(3),
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32_T,
                            offset: 4,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: enum_js,
    });
    tbl.set_specialized_enum_repr(ENUM_TY, SpecializedEnumRepr::IntTag { fieldless: false });
    let mut ref_u32_js = mk_js(REF_U32, false);
    ref_u32_js.shape = JsShape::Pointer(PointerForm::Slot);
    tbl.insert(TypeDescriptor {
        id: REF_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32_T,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: ref_u32_js,
    });

    // Entry switches on `Discriminant(e)` (where `e` is a `Value` with `EnumRepr::IntTag`).
    // In arm `0`, we take a mutable sub-borrow of variant 0's payload AND in a sibling arm we take
    // a mutable sub-borrow of variant 1's payload; neither clobbers `TAG`, so the inner switch
    // on `Discriminant(e)` in arm `0` must fold to `0`, pruning the `99` branch. Also verify
    // `fold_dominating_switch_values` folds a repeated switch on the same scalar discriminant.
    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 10_501,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![ENUM_TY],
            result: U32_T,
        },
    );
    let e_blk = FuncBuilder::ENTRY;
    let e_val = b.param(ENUM_TY, NO_ORIGIN);
    let d0 = b.op(e_blk, OpKind::Discriminant(e_val), DISCR_I32, NO_ORIGIN);
    let b_arm0 = b.block();
    let b_arm1 = b.block();
    let b_inner0 = b.block();
    let b_dead99 = b.block();
    let b_scalar0 = b.block();
    let b_scalar_dead88 = b.block();

    // Mutate variant 0 payload inside `b_arm0`, then re-read discriminant.
    let sub0 = b.op(
        b_arm0,
        OpKind::BorrowView {
            root: Root::Value(e_val),
            path: vec![
                Proj::Downcast { variant: 0 },
                Proj::Field {
                    field: 0,
                    ty: U32_T,
                },
            ],
            mutable: true,
        },
        REF_U32,
        NO_ORIGIN,
    );
    let c5 = b.op(
        b_arm0,
        OpKind::Const(ConstTree::Scalar {
            bits: 5,
            width: IntWidth::W32,
        }),
        U32_T,
        NO_ORIGIN,
    );
    b.effect(b_arm0, OpKind::StoreThrough { ptr: sub0, v: c5 }, NO_ORIGIN);
    let d_re = b.op(b_arm0, OpKind::Discriminant(e_val), DISCR_I32, NO_ORIGIN);
    b.terminate(
        b_arm0,
        RTerm::Switch {
            scrut: d_re,
            scrut_ty: DISCR_I32,
            cases: vec![SwitchCase::bare(0, b_inner0)],
            default: BlockTarget::bare(b_dead99),
        },
    );

    // Repeated switch on already-known `d0` (must be folded by `fold_dominating_switch_values`).
    b.terminate(
        b_inner0,
        RTerm::Switch {
            scrut: d0,
            scrut_ty: DISCR_I32,
            cases: vec![SwitchCase::bare(0, b_scalar0)],
            default: BlockTarget::bare(b_scalar_dead88),
        },
    );
    let r1 = b.op(
        b_scalar0,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        U32_T,
        NO_ORIGIN,
    );
    b.terminate(b_scalar0, RTerm::Return(Some(r1)));
    let r88 = b.op(
        b_scalar_dead88,
        OpKind::Const(ConstTree::Scalar {
            bits: 88,
            width: IntWidth::W32,
        }),
        U32_T,
        NO_ORIGIN,
    );
    b.terminate(b_scalar_dead88, RTerm::Return(Some(r88)));
    let r99 = b.op(
        b_dead99,
        OpKind::Const(ConstTree::Scalar {
            bits: 99,
            width: IntWidth::W32,
        }),
        U32_T,
        NO_ORIGIN,
    );
    b.terminate(b_dead99, RTerm::Return(Some(r99)));

    // Sibling arm mutates variant 1 payload (must NOT poison `compute_discr_aliases`).
    let sub1 = b.op(
        b_arm1,
        OpKind::BorrowView {
            root: Root::Value(e_val),
            path: vec![
                Proj::Downcast { variant: 1 },
                Proj::Field {
                    field: 0,
                    ty: U32_T,
                },
            ],
            mutable: true,
        },
        REF_U32,
        NO_ORIGIN,
    );
    let c2 = b.op(
        b_arm1,
        OpKind::Const(ConstTree::Scalar {
            bits: 2,
            width: IntWidth::W32,
        }),
        U32_T,
        NO_ORIGIN,
    );
    b.effect(b_arm1, OpKind::StoreThrough { ptr: sub1, v: c2 }, NO_ORIGIN);
    b.terminate(b_arm1, RTerm::Return(Some(c2)));

    b.terminate(
        e_blk,
        RTerm::Switch {
            scrut: d0,
            scrut_ty: DISCR_I32,
            cases: vec![SwitchCase::bare(0, b_arm0)],
            default: BlockTarget::bare(b_arm1),
        },
    );

    let mut func = b.finish();
    func.verify(&tbl).expect("pre-dce verifies");
    assert!(run(&mut func, &tbl));
    func.verify(&tbl).expect("post-dce verifies");
    for dead_bits in [88u128, 99u128] {
        assert!(
            !func.blocks.iter().any(|blk| blk.plain_ops.iter().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Const(ConstTree::Scalar {
                        bits,
                        width: IntWidth::W32
                    }) if bits == dead_bits
                )
            })),
            "unreachable arm returning `{dead_bits}` must be pruned by IntTag + dominating switch folds"
        );
    }
}

#[test]
fn dominating_discriminant_does_not_fold_pre_clobber_mem_replace_snapshots() {
    use crate::jir::types::{
        EnumTagLayout, FieldDescriptor, FieldKey, PointerForm, VariantDescriptor, WireEnumRepr,
    };

    const U32_T: TypeId = TypeId(60);
    const DISCR_I32: TypeId = TypeId(61);
    const ENUM_TY: TypeId = TypeId(62);
    const REF_ENUM: TypeId = TypeId(63);

    let mut tbl = TypeTable::new();
    let mk_js = |id: TypeId, is_indirect: bool| JsFacts {
        is_indirect,
        needs_clone: is_indirect,
        ..JsFacts::plain(id)
    };
    let mut u32_js = mk_js(U32_T, false);
    u32_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    tbl.insert(TypeDescriptor {
        id: U32_T,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: u32_js,
    });
    let mut discr_js = mk_js(DISCR_I32, false);
    discr_js.shape = JsShape::Int(IntFacts {
        signed: true,
        width: IntWidth::W32,
    });
    tbl.insert(TypeDescriptor {
        id: DISCR_I32,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: discr_js,
    });
    let mut enum_js = mk_js(ENUM_TY, true);
    enum_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    tbl.insert(TypeDescriptor {
        id: ENUM_TY,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 10_600,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: StrId(2),
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32_T,
                            offset: 4,
                        }]),
                    },
                    VariantDescriptor {
                        name: StrId(3),
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32_T,
                            offset: 4,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: enum_js,
    });
    let mut ref_js = mk_js(REF_ENUM, false);
    ref_js.shape = JsShape::Pointer(PointerForm::Slot);
    tbl.insert(TypeDescriptor {
        id: REF_ENUM,
        name: None,
        kind: TypeKind::Reference {
            pointee: ENUM_TY,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: ref_js,
    });

    // Direction A (`mem::replace` / `rstar::SmallHeap::spill`):
    //   old = Deref(p);
    //   StoreThrough(p, Enum::V1(7));
    //   new_val = Deref(p);
    //   switch Discriminant(new_val) { 0 => 11, default (1) => switch Discriminant(old) { 0 => 22, default => 33 } }
    // `old` was loaded BEFORE `StoreThrough`, so `Discriminant(old)` MUST NOT fold to 1 (arm 22 must survive!).
    let mut b_a = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 10_601,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![REF_ENUM],
            result: U32_T,
            abi: AbiSignature {
                parameters: 1,
                ..Default::default()
            },
        },
    );
    let e_a = RBlockId(0);
    let p_a = b_a.param(REF_ENUM, NO_ORIGIN);
    let old_a = b_a.op(e_a, OpKind::Deref(p_a), ENUM_TY, NO_ORIGIN);
    let c7 = b_a.op(
        e_a,
        OpKind::Const(ConstTree::Scalar {
            bits: 7,
            width: IntWidth::W32,
        }),
        U32_T,
        NO_ORIGIN,
    );
    let v1 = b_a.op(
        e_a,
        OpKind::Aggregate {
            ty: ENUM_TY,
            variant: 1,
            active_field: None,
            fields: vec![c7],
        },
        ENUM_TY,
        NO_ORIGIN,
    );
    let reborrow_a = b_a.op(
        e_a,
        OpKind::BorrowView {
            root: Root::Value(p_a),
            path: vec![Proj::Deref],
            mutable: true,
        },
        REF_ENUM,
        NO_ORIGIN,
    );
    b_a.effect(
        e_a,
        OpKind::StoreThrough {
            ptr: reborrow_a,
            v: v1,
        },
        NO_ORIGIN,
    );
    let new_a = b_a.op(e_a, OpKind::Deref(p_a), ENUM_TY, NO_ORIGIN);
    let d_new = b_a.op(e_a, OpKind::Discriminant(new_a), DISCR_I32, NO_ORIGIN);
    let a_arm0 = b_a.block();
    let a_arm1 = b_a.block();
    let a_old0 = b_a.block();
    let a_old1 = b_a.block();
    b_a.terminate(
        e_a,
        RTerm::Switch {
            scrut: d_new,
            scrut_ty: DISCR_I32,
            cases: vec![SwitchCase::bare(0, a_arm0)],
            default: BlockTarget::bare(a_arm1),
        },
    );
    let r11 = b_a.op(
        a_arm0,
        OpKind::Const(ConstTree::Scalar {
            bits: 11,
            width: IntWidth::W32,
        }),
        U32_T,
        NO_ORIGIN,
    );
    b_a.terminate(a_arm0, RTerm::Return(Some(r11)));
    let d_old = b_a.op(a_arm1, OpKind::Discriminant(old_a), DISCR_I32, NO_ORIGIN);
    b_a.terminate(
        a_arm1,
        RTerm::Switch {
            scrut: d_old,
            scrut_ty: DISCR_I32,
            cases: vec![SwitchCase::bare(0, a_old0)],
            default: BlockTarget::bare(a_old1),
        },
    );
    let r22 = b_a.op(
        a_old0,
        OpKind::Const(ConstTree::Scalar {
            bits: 22,
            width: IntWidth::W32,
        }),
        U32_T,
        NO_ORIGIN,
    );
    b_a.terminate(a_old0, RTerm::Return(Some(r22)));
    let r33 = b_a.op(
        a_old1,
        OpKind::Const(ConstTree::Scalar {
            bits: 33,
            width: IntWidth::W32,
        }),
        U32_T,
        NO_ORIGIN,
    );
    b_a.terminate(a_old1, RTerm::Return(Some(r33)));

    let mut func_a = b_a.finish();
    func_a.verify(&tbl).expect("func_a pre-dce verifies");
    let _ = run(&mut func_a, &tbl);
    func_a.verify(&tbl).expect("func_a post-dce verifies");
    assert!(
        func_a.blocks.iter().any(|blk| blk.plain_ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar {
                    bits: 22,
                    width: IntWidth::W32
                })
            )
        })),
        "pre-clobber mem::replace snapshot `old` must NOT have its discriminant folded to post-store variant"
    );

    // Direction B (symmetric):
    //   old = Deref(p);
    //   StoreThrough(p, Enum::V1(7));
    //   switch Discriminant(old) { 0 => { fresh = Deref(p); switch Discriminant(fresh) { 0 => 44, default => 55 } }, default => 66 }
    // `StoreThrough` occurred between `Deref(p)` (`old`) and `Discriminant(old)`, so `Discriminant(fresh)`
    // MUST NOT fold to 0 (arm 55 must survive!).
    let mut b_b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 10_602,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![REF_ENUM],
            result: U32_T,
            abi: AbiSignature {
                parameters: 1,
                ..Default::default()
            },
        },
    );
    let e_b = RBlockId(0);
    let p_b = b_b.param(REF_ENUM, NO_ORIGIN);
    let old_b = b_b.op(e_b, OpKind::Deref(p_b), ENUM_TY, NO_ORIGIN);
    let c7_b = b_b.op(
        e_b,
        OpKind::Const(ConstTree::Scalar {
            bits: 7,
            width: IntWidth::W32,
        }),
        U32_T,
        NO_ORIGIN,
    );
    let v1_b = b_b.op(
        e_b,
        OpKind::Aggregate {
            ty: ENUM_TY,
            variant: 1,
            active_field: None,
            fields: vec![c7_b],
        },
        ENUM_TY,
        NO_ORIGIN,
    );
    let reborrow_b = b_b.op(
        e_b,
        OpKind::BorrowView {
            root: Root::Value(p_b),
            path: vec![Proj::Deref],
            mutable: true,
        },
        REF_ENUM,
        NO_ORIGIN,
    );
    b_b.effect(
        e_b,
        OpKind::StoreThrough {
            ptr: reborrow_b,
            v: v1_b,
        },
        NO_ORIGIN,
    );
    let d_old_b = b_b.op(e_b, OpKind::Discriminant(old_b), DISCR_I32, NO_ORIGIN);
    let b_arm0 = b_b.block();
    let b_arm1 = b_b.block();
    let b_fresh0 = b_b.block();
    let b_fresh1 = b_b.block();
    b_b.terminate(
        e_b,
        RTerm::Switch {
            scrut: d_old_b,
            scrut_ty: DISCR_I32,
            cases: vec![SwitchCase::bare(0, b_arm0)],
            default: BlockTarget::bare(b_arm1),
        },
    );
    let fresh_b = b_b.op(b_arm0, OpKind::Deref(p_b), ENUM_TY, NO_ORIGIN);
    let d_fresh = b_b.op(b_arm0, OpKind::Discriminant(fresh_b), DISCR_I32, NO_ORIGIN);
    b_b.terminate(
        b_arm0,
        RTerm::Switch {
            scrut: d_fresh,
            scrut_ty: DISCR_I32,
            cases: vec![SwitchCase::bare(0, b_fresh0)],
            default: BlockTarget::bare(b_fresh1),
        },
    );
    let r44 = b_b.op(
        b_fresh0,
        OpKind::Const(ConstTree::Scalar {
            bits: 44,
            width: IntWidth::W32,
        }),
        U32_T,
        NO_ORIGIN,
    );
    b_b.terminate(b_fresh0, RTerm::Return(Some(r44)));
    let r55 = b_b.op(
        b_fresh1,
        OpKind::Const(ConstTree::Scalar {
            bits: 55,
            width: IntWidth::W32,
        }),
        U32_T,
        NO_ORIGIN,
    );
    b_b.terminate(b_fresh1, RTerm::Return(Some(r55)));
    let r66 = b_b.op(
        b_arm1,
        OpKind::Const(ConstTree::Scalar {
            bits: 66,
            width: IntWidth::W32,
        }),
        U32_T,
        NO_ORIGIN,
    );
    b_b.terminate(b_arm1, RTerm::Return(Some(r66)));

    let mut func_b = b_b.finish();
    func_b.verify(&tbl).expect("func_b pre-dce verifies");
    let _ = run(&mut func_b, &tbl);
    func_b.verify(&tbl).expect("func_b post-dce verifies");
    assert!(
        func_b
            .blocks
            .iter()
            .any(|blk| blk.plain_ops.iter().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 55,
                        width: IntWidth::W32
                    })
                )
            })),
        "post-clobber fresh Deref must NOT fold to stale pre-clobber outer switch discriminant"
    );
}

#[test]
fn dead_cell_drop_none_clears_native_map_insert_result_in_one_pass() {
    use crate::jir::repr::{
        Carrier, NativeMapAction, NativeMapKey, NativeMapMeta, NativeMapOp, NativeMapStorage,
    };
    use crate::jir::semantic::{DirectItemRef, DropGlue};
    use crate::jir::types::{AdtKind, FieldDescriptor, FieldKey, VariantDescriptor};

    const UNIT: TypeId = TypeId(10);
    const U32_T: TypeId = TypeId(11);
    const MAP_TY: TypeId = TypeId(12);
    const OPT_U32: TypeId = TypeId(13);

    let mut tbl = table();
    tbl.insert(TypeDescriptor {
        id: UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(UNIT),
    });
    let mut u32_js = JsFacts::plain(U32_T);
    u32_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    tbl.insert(TypeDescriptor {
        id: U32_T,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: u32_js,
    });
    let mut map_js = JsFacts::plain(MAP_TY);
    map_js.is_indirect = true;
    tbl.insert(TypeDescriptor {
        id: MAP_TY,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 400,
            },
            args: vec![U32_T, U32_T],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: map_js,
    });
    let mut opt_js = JsFacts::plain(OPT_U32);
    opt_js.is_indirect = true;
    opt_js.shape = JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
    tbl.insert(TypeDescriptor {
        id: OPT_U32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 401,
            },
            args: vec![U32_T],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: StrId(1),
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: StrId(2),
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32_T,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    boundary_kind: EnumBoundaryKind::Option,
                    ..EnumMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: opt_js,
    });

    let meta = NativeMapMeta {
        map_ty: MAP_TY,
        key_ty: U32_T,
        storage: NativeMapStorage::JsMap {
            val_ty: U32_T,
            unboxed_values: true,
            preserve_key: false,
            is_btree_str: false,
        },
        checks_hash_capacity: false,
    };

    let build_fn = |glue: DropGlue| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 10_701,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![MAP_TY, U32_T, U32_T],
                result: UNIT,
                abi: AbiSignature {
                    parameters: 3,
                    ..Default::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let map = b.param(MAP_TY, NO_ORIGIN);
        let key = b.param(U32_T, NO_ORIGIN);
        let val = b.param(U32_T, NO_ORIGIN);
        let cell = b.cell(OPT_U32, false, NO_ORIGIN);
        b.effect(entry, OpKind::CellAlloc(cell), NO_ORIGIN);
        let ins_res = b.op(
            entry,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta,
                action: NativeMapAction::Insert {
                    map,
                    key: NativeMapKey::Direct {
                        val: key,
                        is_bool: false,
                    },
                    val,
                },
            })),
            OPT_U32,
            NO_ORIGIN,
        );
        b.effect(entry, OpKind::CellStore { cell, v: ins_res }, NO_ORIGIN);
        b.effect(
            entry,
            OpKind::Drop {
                root: Root::Cell(cell),
                path: Vec::new(),
                glue,
            },
            NO_ORIGIN,
        );
        let unit_v = b.op(
            entry,
            OpKind::Aggregate {
                ty: UNIT,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            UNIT,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(Some(unit_v)));
        let func = b.finish();
        func.verify(&tbl).expect("pre-dce verifies");
        func
    };

    // Positive: `DropGlue::None` on dead cell sweeps CellAlloc/CellStore/Drop AND clears Insert result.
    let mut f_noop = build_fn(DropGlue::None);
    assert!(run(&mut f_noop, &tbl));
    f_noop.verify(&tbl).expect("post-dce noop verifies");
    let ins_op = f_noop.blocks[FuncBuilder::ENTRY]
        .plain_ops
        .iter()
        .find(|op| matches!(op.kind, OpKind::NativeMap(_)))
        .expect("Insert must survive");
    assert_eq!(
        ins_op.result, None,
        "unused NativeMap::Insert after dead CellStore+DropGlue::None must become void fast path"
    );
    assert!(
        !f_noop.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .iter()
            .any(|op| matches!(
                op.kind,
                OpKind::CellAlloc(_) | OpKind::CellStore { .. } | OpKind::Drop { .. }
            )),
        "dead cell alloc/store/noop drop must be completely swept"
    );

    // Negative (soundness): observable `DropGlue::Direct` must keep Insert's result and Drop alive.
    let mut f_obs = build_fn(DropGlue::Direct(DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 999,
            },
            instantiation: 0,
        },
        link_name: StrId(9),
    }));
    let _ = run(&mut f_obs, &tbl);
    f_obs.verify(&tbl).expect("post-dce observable verifies");
    let ins_obs = f_obs.blocks[FuncBuilder::ENTRY]
        .plain_ops
        .iter()
        .find(|op| matches!(op.kind, OpKind::NativeMap(_)))
        .expect("Insert must survive");
    assert!(
        ins_obs.result.is_some(),
        "observable Drop on overwritten Option<V> MUST preserve NativeMap::Insert return value"
    );
    assert!(
        f_obs.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .iter()
            .any(|op| matches!(
                op.kind,
                OpKind::Drop {
                    glue: DropGlue::Direct(_),
                    ..
                }
            )),
        "observable Drop must remain alive"
    );
    let _ = Carrier::Baseline;
}

#[test]
fn dominating_absent_map_insert_folds_to_void_and_elides_option_none_drop() {
    use crate::jir::repr::{
        Carrier, CarrierPolicy, NativeMapAction, NativeMapKey, NativeMapMeta, NativeMapOp,
        NativeMapStorage,
    };
    use crate::jir::semantic::{DirectItemRef, DropGlue, StandardOperation};
    use crate::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, TransparentField, VariantDescriptor,
    };

    const UNIT: TypeId = TypeId(10);
    const BOOL_T: TypeId = TypeId(11);
    const U32_T: TypeId = TypeId(12);
    const MAP_TY: TypeId = TypeId(13);
    const OPT_U32: TypeId = TypeId(14);
    const GUARD_WRAP: TypeId = TypeId(15);

    let mut tbl = table();
    tbl.insert(TypeDescriptor {
        id: UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(UNIT),
    });
    tbl.insert(TypeDescriptor {
        id: BOOL_T,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: JsFacts::plain(BOOL_T),
    });
    let mut u32_js = JsFacts::plain(U32_T);
    u32_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    tbl.insert(TypeDescriptor {
        id: U32_T,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: u32_js,
    });
    let mut map_js = JsFacts::plain(MAP_TY);
    map_js.is_indirect = true;
    tbl.insert(TypeDescriptor {
        id: MAP_TY,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 410,
            },
            args: vec![U32_T, U32_T],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: map_js,
    });
    let mut opt_js = JsFacts::plain(OPT_U32);
    opt_js.is_indirect = true;
    opt_js.shape = JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
    tbl.insert(TypeDescriptor {
        id: OPT_U32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 411,
            },
            args: vec![U32_T],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: StrId(1),
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: StrId(2),
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32_T,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    boundary_kind: EnumBoundaryKind::Option,
                    ..EnumMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: opt_js,
    });
    let mut guard_js = JsFacts::plain(GUARD_WRAP);
    guard_js.is_indirect = true;
    guard_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: OPT_U32,
    });
    guard_js.peeled = OPT_U32;
    tbl.insert(TypeDescriptor {
        id: GUARD_WRAP,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 412,
            },
            args: vec![U32_T],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(3),
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: OPT_U32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: guard_js,
    });

    let meta = NativeMapMeta {
        map_ty: MAP_TY,
        key_ty: U32_T,
        storage: NativeMapStorage::JsMap {
            val_ty: U32_T,
            unboxed_values: true,
            preserve_key: false,
            is_btree_str: false,
        },
        checks_hash_capacity: false,
    };
    let direct_drop = DropGlue::Direct(DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 998,
            },
            instantiation: 0,
        },
        link_name: StrId(8),
    });

    #[derive(Clone, Copy)]
    enum Scenario {
        CleanMissWithPureAlloc,
        InterveningMapBarrier,
        InnerLoopInMiss,
    }

    let build_probe_insert = |scenario: Scenario| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 10_702,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![MAP_TY, U32_T, U32_T, BOOL_T],
                result: UNIT,
                abi: AbiSignature {
                    parameters: 4,
                    ..Default::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let miss = b.block();
        let hit = b.block();
        let map = b.param(MAP_TY, NO_ORIGIN);
        let key = b.param(U32_T, NO_ORIGIN);
        let val = b.param(U32_T, NO_ORIGIN);
        let cond = b.param(BOOL_T, NO_ORIGIN);
        let probe = b.op_with_carrier(
            entry,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta,
                action: NativeMapAction::Probe {
                    map,
                    key: NativeMapKey::Direct {
                        val: key,
                        is_bool: false,
                    },
                },
            })),
            UNIT,
            Carrier::NativeMap,
            NO_ORIGIN,
        );
        let is_hit = b.op(
            entry,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta,
                action: NativeMapAction::SlotIsHit { slot: probe },
            })),
            BOOL_T,
            NO_ORIGIN,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: is_hit,
                scrut_ty: BOOL_T,
                cases: vec![SwitchCase::bare(0, miss)],
                default: BlockTarget::bare(hit),
            },
        );

        let target_bb = match scenario {
            Scenario::InnerLoopInMiss => {
                let loop_bb = b.block();
                b.terminate(miss, RTerm::Goto(BlockTarget::bare(loop_bb)));
                loop_bb
            }
            _ => miss,
        };

        match scenario {
            Scenario::CleanMissWithPureAlloc => {
                let _ = b.op(
                    target_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 500,
                                },
                                instantiation: 0,
                            },
                            link_name: StrId(5),
                        },
                        args: vec![val],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecFromArray),
                    },
                    U32_T,
                    NO_ORIGIN,
                );
            }
            Scenario::InterveningMapBarrier => {
                let _ = b.op(
                    target_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 501,
                                },
                                instantiation: 0,
                            },
                            link_name: StrId(6),
                        },
                        args: vec![map, key],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    UNIT,
                    NO_ORIGIN,
                );
            }
            Scenario::InnerLoopInMiss => {}
        }

        let cell = b.cell(OPT_U32, false, NO_ORIGIN);
        b.effect(target_bb, OpKind::CellAlloc(cell), NO_ORIGIN);
        let ins_res = b.op(
            target_bb,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta,
                action: NativeMapAction::Insert {
                    map,
                    key: NativeMapKey::Direct {
                        val: key,
                        is_bool: false,
                    },
                    val,
                },
            })),
            OPT_U32,
            NO_ORIGIN,
        );
        b.effect(target_bb, OpKind::CellStore { cell, v: ins_res }, NO_ORIGIN);
        b.effect(
            target_bb,
            OpKind::Drop {
                root: Root::Cell(cell),
                path: Vec::new(),
                glue: direct_drop,
            },
            NO_ORIGIN,
        );

        let unit_hit = b.op(
            hit,
            OpKind::Aggregate {
                ty: UNIT,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            UNIT,
            NO_ORIGIN,
        );
        b.terminate(hit, RTerm::Return(Some(unit_hit)));

        if matches!(scenario, Scenario::InnerLoopInMiss) {
            b.terminate(
                target_bb,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL_T,
                    cases: vec![SwitchCase::bare(1, target_bb)],
                    default: BlockTarget::bare(hit),
                },
            );
        } else {
            let unit_miss = b.op(
                target_bb,
                OpKind::Aggregate {
                    ty: UNIT,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                UNIT,
                NO_ORIGIN,
            );
            b.terminate(target_bb, RTerm::Return(Some(unit_miss)));
        }

        let carriers = CarrierPolicy::BASELINE.with(Carrier::NativeMap);
        let func = b.finish();
        func.verify_carriers(&tbl, carriers)
            .expect("pre-dce verifies");
        func
    };

    // Positive: clean dominating miss folds Insert to void and rewrites uses of the old return
    // value to synthesized `Option::None` (while preserving `OpKind::Drop` in JIR-SSA so drop
    // traces remain identical; JS lowering's `lower_drop` elides known-None Option drops).
    let carriers = CarrierPolicy::BASELINE.with(Carrier::NativeMap);
    let mut f_ok = build_probe_insert(Scenario::CleanMissWithPureAlloc);
    assert!(run(&mut f_ok, &tbl));
    f_ok.verify_carriers(&tbl, carriers)
        .expect("post-dce clean miss verifies");
    let ins_ok = f_ok
        .blocks
        .iter()
        .flat_map(|blk| blk.plain_ops.iter())
        .find(|op| {
            matches!(
                &op.kind,
                OpKind::NativeMap(m) if matches!(m.action, NativeMapAction::Insert { .. })
            )
        })
        .expect("Insert must survive");
    assert_eq!(
        ins_ok.result, None,
        "dominating Probe miss must fold Insert into void fast path"
    );
    let stored_val = f_ok
        .blocks
        .iter()
        .flat_map(|blk| blk.plain_ops.iter())
        .find_map(|op| match op.kind {
            OpKind::CellStore { v, .. } => Some(v),
            _ => None,
        })
        .expect("CellStore must survive");
    assert!(
        f_ok.blocks
            .iter()
            .flat_map(|blk| blk.plain_ops.iter())
            .any(|op| {
                op.result == Some(stored_val)
                    && matches!(
                        &op.kind,
                        OpKind::Aggregate {
                            ty,
                            variant: 0,
                            fields,
                            ..
                        } if *ty == OPT_U32 && fields.is_empty()
                    )
            }),
        "folded Insert's return value use must be rewritten to synthesized Option::None"
    );
    assert!(
        f_ok.blocks
            .iter()
            .flat_map(|blk| blk.plain_ops.iter())
            .any(|op| matches!(op.kind, OpKind::Drop { .. })),
        "JIR-SSA DCE must preserve OpKind::Drop for semantic trace equality (JS lowering elides known-None drops)"
    );

    // Negative 1 & 2: intervening ordinary Call barrier OR inner loop MUST preserve Insert result.
    for (label, scenario) in [
        ("intervening call barrier", Scenario::InterveningMapBarrier),
        ("inner loop in miss branch", Scenario::InnerLoopInMiss),
    ] {
        let mut f_bad = build_probe_insert(scenario);
        let _ = run(&mut f_bad, &tbl);
        f_bad
            .verify_carriers(&tbl, carriers)
            .expect("post-dce negative verifies");
        let ins_bad = f_bad
            .blocks
            .iter()
            .flat_map(|blk| blk.plain_ops.iter())
            .find(|op| {
                matches!(
                    &op.kind,
                    OpKind::NativeMap(m) if matches!(m.action, NativeMapAction::Insert { .. })
                )
            })
            .expect("Insert must survive");
        assert!(
            ins_bad.result.is_some(),
            "{label} MUST NOT fold NativeMap::Insert to void"
        );
    }

    // Negative 3: transparent wrapper `struct Guard(Option<u32>)` with custom Drop MUST NOT elide
    // its Drop even when the inner Option is known-None (`peeled(Guard) != Guard`).
    let mut bg = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 10_703,
            },
            instantiation: 0,
        },
        Signature {
            arguments: Vec::new(),
            result: UNIT,
            abi: AbiSignature::default(),
        },
    );
    let e = FuncBuilder::ENTRY;
    let none_v = bg.op(
        e,
        OpKind::Aggregate {
            ty: OPT_U32,
            variant: 0,
            active_field: None,
            fields: Vec::new(),
        },
        OPT_U32,
        NO_ORIGIN,
    );
    let guard_v = bg.op(
        e,
        OpKind::Aggregate {
            ty: GUARD_WRAP,
            variant: 0,
            active_field: None,
            fields: vec![none_v],
        },
        GUARD_WRAP,
        NO_ORIGIN,
    );
    let cell = bg.cell(GUARD_WRAP, false, NO_ORIGIN);
    bg.effect(e, OpKind::CellAlloc(cell), NO_ORIGIN);
    bg.effect(e, OpKind::CellStore { cell, v: guard_v }, NO_ORIGIN);
    bg.effect(
        e,
        OpKind::Drop {
            root: Root::Cell(cell),
            path: Vec::new(),
            glue: direct_drop,
        },
        NO_ORIGIN,
    );
    let unit_v = bg.op(
        e,
        OpKind::Aggregate {
            ty: UNIT,
            variant: 0,
            active_field: None,
            fields: Vec::new(),
        },
        UNIT,
        NO_ORIGIN,
    );
    bg.terminate(e, RTerm::Return(Some(unit_v)));
    let mut fg = bg.finish();
    fg.verify(&tbl).expect("guard pre-dce verifies");
    let _ = run(&mut fg, &tbl);
    fg.verify(&tbl).expect("guard post-dce verifies");
    assert!(
        fg.blocks[e].plain_ops.iter().any(|op| matches!(
            op.kind,
            OpKind::Drop {
                glue: DropGlue::Direct(_),
                ..
            }
        )),
        "transparent wrapper around Option::None MUST keep its own DropGlue::Direct"
    );
}

#[test]
fn cross_block_owned_vec_and_native_map_copy_elision_and_loop_soundness() {
    use crate::jir::semantic::StandardOperation;
    use crate::jir::types::AdtKind;

    const BOOL_T: TypeId = TypeId(10);
    const VEC_U32: TypeId = TypeId(11);
    const PAIR_VEC: TypeId = TypeId(12);

    let mut tbl = table();
    tbl.insert(TypeDescriptor {
        id: BOOL_T,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: JsFacts::plain(BOOL_T),
    });
    let mut vec_js = JsFacts::plain(VEC_U32);
    vec_js.is_indirect = true;
    vec_js.needs_clone = true;
    tbl.insert(TypeDescriptor {
        id: VEC_U32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 420,
            },
            args: vec![I32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: vec_js,
    });
    let mut pair_js = JsFacts::plain(PAIR_VEC);
    pair_js.is_indirect = true;
    pair_js.needs_clone = true;
    tbl.insert(TypeDescriptor {
        id: PAIR_VEC,
        name: None,
        kind: TypeKind::Tuple(vec![VEC_U32, VEC_U32]),
        layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(4).unwrap()),
        js: pair_js,
    });

    let direct_callee = RCallee::Direct {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 421,
            },
            instantiation: 0,
        },
        link_name: StrId(1),
    };

    // Positive: cross-block single-use `Copy(vec)` from `NativeVecFromArray` becomes `Move`.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 10_710,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![I32],
                result: VEC_U32,
                abi: AbiSignature {
                    parameters: 1,
                    ..Default::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let next = b.block();
        let x = b.param(I32, NO_ORIGIN);
        let v = b.op(
            entry,
            OpKind::Call {
                callee: direct_callee,
                args: vec![x],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecFromArray),
            },
            VEC_U32,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(next)));
        let c = b.op(next, OpKind::Copy(v), VEC_U32, NO_ORIGIN);
        b.terminate(next, RTerm::Return(Some(c)));
        let mut func = b.finish();
        func.verify(&tbl).expect("pre-dce verifies");
        assert!(run(&mut func, &tbl));
        func.verify(&tbl).expect("post-dce verifies");
        let copies: usize = func
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter(|op| matches!(op.kind, OpKind::Copy(_)))
            .count();
        assert_eq!(
            copies, 0,
            "cross-block single-use Vec Copy must become Move"
        );
    }

    // Negative 1: `Copy(vec)` inside a loop whose def is outside the loop MUST stay `Copy`.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 10_711,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![I32, BOOL_T],
                result: VEC_U32,
                abi: AbiSignature {
                    parameters: 2,
                    ..Default::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let loop_bb = b.block();
        let exit_bb = b.block();
        let x = b.param(I32, NO_ORIGIN);
        let cond = b.param(BOOL_T, NO_ORIGIN);
        let v = b.op(
            entry,
            OpKind::Call {
                callee: direct_callee,
                args: vec![x],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecFromArray),
            },
            VEC_U32,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(loop_bb)));
        let c = b.op(loop_bb, OpKind::Copy(v), VEC_U32, NO_ORIGIN);
        b.terminate(
            loop_bb,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL_T,
                cases: vec![SwitchCase::bare(1, loop_bb)],
                default: BlockTarget::new(exit_bb, vec![c]),
            },
        );
        let ret_v = b.block_param(exit_bb, VEC_U32, NO_ORIGIN);
        b.terminate(exit_bb, RTerm::Return(Some(ret_v)));
        let mut func = b.finish();
        func.verify(&tbl).expect("loop pre-dce verifies");
        let _ = run(&mut func, &tbl);
        func.verify(&tbl).expect("loop post-dce verifies");
        let copies: usize = func
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter(|op| matches!(op.kind, OpKind::Copy(_)))
            .count();
        assert_eq!(
            copies, 1,
            "Vec Copy inside loop body with outer def MUST remain Copy"
        );
    }

    // Negative 2: 2-use Vec and Runtime callee MUST stay `Copy`.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 10_712,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![I32],
                result: PAIR_VEC,
                abi: AbiSignature {
                    parameters: 1,
                    ..Default::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let x = b.param(I32, NO_ORIGIN);
        let v = b.op(
            entry,
            OpKind::Call {
                callee: direct_callee,
                args: vec![x],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecFromArray),
            },
            VEC_U32,
            NO_ORIGIN,
        );
        let c1 = b.op(entry, OpKind::Copy(v), VEC_U32, NO_ORIGIN);
        let c2 = b.op(entry, OpKind::Copy(v), VEC_U32, NO_ORIGIN);
        let pair = b.op(
            entry,
            OpKind::Aggregate {
                ty: PAIR_VEC,
                variant: 0,
                active_field: None,
                fields: vec![c1, c2],
            },
            PAIR_VEC,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(Some(pair)));
        let mut func = b.finish();
        func.verify(&tbl).expect("2-use pre-dce verifies");
        let _ = run(&mut func, &tbl);
        let copies: usize = func
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter(|op| matches!(op.kind, OpKind::Copy(_)))
            .count();
        assert_eq!(copies, 2, "two-use Vec Copies MUST remain Copy");
    }
}

#[test]
fn pure_typed_array_slice_copy_dce_and_cfg_merge_sweep() {
    use mires_object::jir::types::{FloatWidth, PointerForm};

    const BOOL_T: TypeId = TypeId(700);
    const F64_T: TypeId = TypeId(701);
    const ARR2: TypeId = TypeId(702);
    const REF_F64: TypeId = TypeId(703);
    const MUT_REF_ARR2: TypeId = TypeId(704);

    let mut tbl = TypeTable::new();
    tbl.insert(TypeDescriptor {
        id: BOOL_T,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts::plain(BOOL_T),
    });
    tbl.insert(TypeDescriptor {
        id: F64_T,
        name: None,
        kind: TypeKind::Float(FloatWidth::F64),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: JsFacts::plain(F64_T),
    });
    let mut arr_js = JsFacts::plain(ARR2);
    arr_js.is_indirect = true;
    arr_js.needs_clone = true;
    tbl.insert(TypeDescriptor {
        id: ARR2,
        name: None,
        kind: TypeKind::Array {
            element: F64_T,
            length: 2,
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
        js: arr_js,
    });
    let mut ref_f64_js = JsFacts::plain(REF_F64);
    ref_f64_js.shape = JsShape::Pointer(PointerForm::Slot);
    tbl.insert(TypeDescriptor {
        id: REF_F64,
        name: None,
        kind: TypeKind::Reference {
            pointee: F64_T,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: ref_f64_js,
    });
    let mut mut_ref_js = JsFacts::plain(MUT_REF_ARR2);
    mut_ref_js.shape = JsShape::Pointer(PointerForm::Thin);
    tbl.insert(TypeDescriptor {
        id: MUT_REF_ARR2,
        name: None,
        kind: TypeKind::Reference {
            pointee: ARR2,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: mut_ref_js,
    });

    // Positive: diamond merge of `[f64; 2]` `Copy` ops read via `BorrowView(ConstantIndex(0)) ->
    // Deref` must forward both copies and sweep BOTH `.slice()` `Copy` ops in full DCE.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 10_720,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![BOOL_T, ARR2, ARR2],
                result: F64_T,
                abi: AbiSignature {
                    parameters: 3,
                    ..Default::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let left = b.block();
        let right = b.block();
        let merge = b.block();
        let cond = b.param(BOOL_T, NO_ORIGIN);
        let a1 = b.param(ARR2, NO_ORIGIN);
        let a2 = b.param(ARR2, NO_ORIGIN);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL_T,
                cases: vec![SwitchCase::bare(1, left)],
                default: BlockTarget::bare(right),
            },
        );
        let c1 = b.op(left, OpKind::Copy(a1), ARR2, NO_ORIGIN);
        b.terminate(left, RTerm::Goto(BlockTarget::new(merge, vec![c1])));
        let c2 = b.op(right, OpKind::Copy(a2), ARR2, NO_ORIGIN);
        b.terminate(right, RTerm::Goto(BlockTarget::new(merge, vec![c2])));
        let p = b.block_param(merge, ARR2, NO_ORIGIN);
        let elem_ref = b.op(
            merge,
            OpKind::BorrowView {
                root: Root::Value(p),
                path: vec![Proj::ConstantIndex {
                    offset: 0,
                    min_length: 2,
                    from_end: false,
                }],
                mutable: false,
            },
            REF_F64,
            NO_ORIGIN,
        );
        let x = b.op(merge, OpKind::Deref(elem_ref), F64_T, NO_ORIGIN);
        b.terminate(merge, RTerm::Return(Some(x)));
        let mut func = b.finish();
        func.verify(&tbl).expect("pre-dce verifies");
        assert!(run(&mut func, &tbl));
        func.verify(&tbl).expect("post-dce verifies");
        let copies: usize = func
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter(|op| matches!(op.kind, OpKind::Copy(_)))
            .count();
        assert_eq!(
            copies, 0,
            "all redundant [f64; 2] Copy (.slice()) ops feeding read-only BorrowView -> Deref across CFG merge must be eliminated"
        );
    }

    // Negative: intervening `StoreThrough` before `Deref` MUST preserve `Copy`.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 10_721,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![ARR2, MUT_REF_ARR2],
                result: F64_T,
                abi: AbiSignature {
                    parameters: 2,
                    ..Default::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let a = b.param(ARR2, NO_ORIGIN);
        let mptr = b.param(MUT_REF_ARR2, NO_ORIGIN);
        let c = b.op(entry, OpKind::Copy(a), ARR2, NO_ORIGIN);
        b.effect(entry, OpKind::StoreThrough { ptr: mptr, v: a }, NO_ORIGIN);
        let elem_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(c),
                path: vec![Proj::ConstantIndex {
                    offset: 0,
                    min_length: 2,
                    from_end: false,
                }],
                mutable: false,
            },
            REF_F64,
            NO_ORIGIN,
        );
        let x = b.op(entry, OpKind::Deref(elem_ref), F64_T, NO_ORIGIN);
        b.terminate(entry, RTerm::Return(Some(x)));
        let mut func = b.finish();
        func.verify(&tbl).expect("pre-dce verifies");
        let _ = run(&mut func, &tbl);
        func.verify(&tbl).expect("post-dce verifies");
        let copies: usize = func
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter(|op| matches!(op.kind, OpKind::Copy(_)))
            .count();
        assert_eq!(
            copies, 1,
            "Copy before intervening StoreThrough mutation MUST survive"
        );
    }
}

#[test]
fn unused_pure_standard_ops_are_swept_while_mutating_or_panicking_stay() {
    use crate::jir::semantic::StandardOperation;

    let std_call = |std_op: StandardOperation, args: Vec<ValueId>| OpKind::Call {
        callee: RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            link_name: StrId(0),
        },
        args,
        track_caller: CallerLocation::None,
        semantic: CallSemantic::Standard(std_op),
    };

    const REF_I32: TypeId = TypeId(3);
    let mut tbl = table();
    tbl.insert(TypeDescriptor {
        id: REF_I32,
        name: None,
        kind: TypeKind::Reference {
            pointee: I32,
            mutable: false,
        },
        layout: LayoutFacts::unknown(true),
        js: JsFacts::plain(REF_I32),
    });

    let one_arg_builder = || {
        FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 42,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![REF_I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            },
        )
    };

    // Dead read-only StandardOperations (and dead BorrowViews feeding them) are swept without an oracle.
    for std_op in [
        StandardOperation::NativeVecAsSlice,
        StandardOperation::NativeVecAsMutSlice,
        StandardOperation::VecAsSlice,
        StandardOperation::VecAsMutSlice,
        StandardOperation::VecLen,
        StandardOperation::VecCapacity,
        StandardOperation::NativeVecCapacity,
        StandardOperation::NativeVecAsPtr,
        StandardOperation::NativeVecAsMutPtr,
        StandardOperation::NativeStrAsStr,
        StandardOperation::NativeStrLen,
        StandardOperation::StrLen,
        StandardOperation::BTreeMapLen,
    ] {
        let mut b = one_arg_builder();
        let entry = FuncBuilder::ENTRY;
        let arg = b.param(REF_I32, NO_ORIGIN);
        let dead_view = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(arg),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_I32,
            NO_ORIGIN,
        );
        let _dead_call = b.op(entry, std_call(std_op, vec![dead_view]), I32, NO_ORIGIN);
        b.effect(entry, std_call(std_op, vec![dead_view]), NO_ORIGIN);
        let kept = b.op(entry, constant(7), I32, NO_ORIGIN);
        b.terminate(entry, RTerm::Return(Some(kept)));
        let mut func = b.finish();
        func.verify(&tbl).expect("pre-dce verifies");
        assert!(run(&mut func, &tbl), "dead {std_op:?} should be removed");
        func.verify(&tbl).expect("post-dce verifies");
        assert_eq!(
            func.blocks[RBlockId(0)].plain_ops.len(),
            1,
            "dead {std_op:?} and its dead BorrowView must be swept"
        );
        assert!(matches!(
            func.blocks[RBlockId(0)].plain_ops[0].kind,
            OpKind::Const(_)
        ));
    }

    // Mutating or panicking StandardOperations MUST stay even when their result is unused.
    for std_op in [
        StandardOperation::VecPush,
        StandardOperation::NativeVecPush,
        StandardOperation::VecIndex,
        StandardOperation::VecWithCapacity,
        StandardOperation::VecReserve,
    ] {
        let mut b = one_arg_builder();
        let entry = FuncBuilder::ENTRY;
        let arg = b.param(REF_I32, NO_ORIGIN);
        let _unused = b.op(entry, std_call(std_op, vec![arg]), I32, NO_ORIGIN);
        let kept = b.op(entry, constant(7), I32, NO_ORIGIN);
        b.terminate(entry, RTerm::Return(Some(kept)));
        let mut func = b.finish();
        func.verify(&tbl).expect("pre-dce verifies");
        assert!(!run(&mut func, &tbl), "{std_op:?} must not be deleted");
        assert_eq!(func.blocks[RBlockId(0)].plain_ops.len(), 2);
    }
}

#[test]
fn threads_two_level_tag_switches_and_eliminates_loop_invariant_phi_with_witnesses() {
    const BOOL: TypeId = TypeId(2);
    let mut tbl = table();
    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: JsFacts::plain(BOOL),
    });

    // 1. Positive (`prosemirror` `$y` `ContentMatch::match_nodes` shape):
    //    Outer loop carries `(c, d)` where `c` is initialized to `init_c` (entry param).
    //    Inner search exits to `merge_k(k, l)` passing `(0, 0)` on miss or `(1, next_d)` on hit.
    //    `merge_k` switches on `k` to `k_miss` -> `merge_m(0, 0, 0)` or `k_hit` -> `merge_m(1, c, l)`.
    //    `merge_m` switches on `m` to `exit_miss` (`return 0`) or `loop_back` -> `hdr(n, o)`.
    //    2-level constant-param jump-threading MUST bypass both `merge_k` and `merge_m`, record
    //    valid `BranchFold` witnesses, and collapse `c` to `init_c`!
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 9910,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![I32, I32, I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let init_c = b.param(I32, NO_ORIGIN);
        let init_d = b.param(I32, NO_ORIGIN);
        let limit = b.param(I32, NO_ORIGIN);

        let hdr = b.block();
        let inner = b.block();
        let merge_k = b.block();
        let k_miss = b.block();
        let k_hit = b.block();
        let merge_m = b.block();
        let exit_done = b.block();
        let exit_miss = b.block();
        let loop_back = b.block();

        let c0 = b.op(entry, constant(0), I32, NO_ORIGIN);
        let c1 = b.op(entry, constant(1), I32, NO_ORIGIN);
        let p_c = b.block_param(hdr, I32, NO_ORIGIN);
        let p_d = b.block_param(hdr, I32, NO_ORIGIN);
        let p_k = b.block_param(merge_k, I32, NO_ORIGIN);
        let p_l = b.block_param(merge_k, I32, NO_ORIGIN);
        let p_m = b.block_param(merge_m, I32, NO_ORIGIN);
        let p_n = b.block_param(merge_m, I32, NO_ORIGIN);
        let p_o = b.block_param(merge_m, I32, NO_ORIGIN);

        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(hdr, vec![init_c, init_d])),
        );

        let done = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: p_d,
                r: limit,
                ty: I32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, exit_done)],
                default: BlockTarget::bare(inner),
            },
        );

        let next_d = b.op(
            inner,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: p_d,
                r: c1,
                ty: I32,
            },
            I32,
            NO_ORIGIN,
        );
        let hit = b.op(
            inner,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: next_d,
                r: p_c,
                ty: I32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            inner,
            RTerm::Switch {
                scrut: hit,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::new(
                    1,
                    BlockTarget::new(merge_k, vec![c1, next_d]),
                )],
                default: BlockTarget::new(merge_k, vec![c0, c0]),
            },
        );

        b.terminate(
            merge_k,
            RTerm::Switch {
                scrut: p_k,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(0, k_miss)],
                default: BlockTarget::bare(k_hit),
            },
        );
        b.terminate(
            k_miss,
            RTerm::Goto(BlockTarget::new(merge_m, vec![c0, c0, c0])),
        );
        b.terminate(
            k_hit,
            RTerm::Goto(BlockTarget::new(merge_m, vec![c1, p_c, p_l])),
        );
        b.terminate(
            merge_m,
            RTerm::Switch {
                scrut: p_m,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(0, exit_miss)],
                default: BlockTarget::bare(loop_back),
            },
        );
        b.terminate(
            loop_back,
            RTerm::Goto(BlockTarget::new(hdr, vec![p_n, p_o])),
        );
        let res_done = b.op(
            exit_done,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: p_c,
                r: p_d,
                ty: I32,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(exit_done, RTerm::Return(Some(res_done)));
        b.terminate(exit_miss, RTerm::Return(Some(c0)));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre-dce 2-level tag verifies");
        let mut witnesses = Vec::new();
        assert!(run_with(
            &mut func,
            &tbl,
            &Options::default(),
            &mut witnesses
        ));
        func.verify(&tbl).expect("post-dce 2-level tag verifies");
        assert!(
            !witnesses.is_empty(),
            "constant-param jump-threading must emit ClosedWitness::BranchFold"
        );
        for w in &witnesses {
            w.check(&tbl)
                .expect("BranchFold witness must check cleanly");
        }
        // `hdr` (block 1) must have only 1 remaining param (`p_d`); `p_c` collapsed to `init_c`!
        assert_eq!(
            func.blocks[RBlockId(1)].params.len(),
            1,
            "loop-invariant `c` phi must be eliminated after 2-level tag threading"
        );
    }

    // 2. Positive: mutual 2-phi loop-invariant cycle (`p1 <- {init, p2}`, `p2 <- {p1, p2}`)
    //    collapses both `p1` and `p2` to `init` in one `remove_trivial_params` pass!
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 9911,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![I32, I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let init_c = b.param(I32, NO_ORIGIN);
        let n = b.param(I32, NO_ORIGIN);
        let h1 = b.block();
        let h2 = b.block();
        let exit = b.block();
        let c1 = b.op(entry, constant(1), I32, NO_ORIGIN);
        let p1 = b.block_param(h1, I32, NO_ORIGIN);
        let cnt1 = b.block_param(h1, I32, NO_ORIGIN);
        let p2 = b.block_param(h2, I32, NO_ORIGIN);
        let cnt2 = b.block_param(h2, I32, NO_ORIGIN);

        b.terminate(entry, RTerm::Goto(BlockTarget::new(h1, vec![init_c, n])));
        let done1 = b.op(
            h1,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: cnt1,
                r: p1,
                ty: I32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            h1,
            RTerm::Switch {
                scrut: done1,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, exit)],
                default: BlockTarget::new(h2, vec![p1, cnt1]),
            },
        );
        let next_cnt = b.op(
            h2,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: cnt2,
                r: c1,
                ty: I32,
            },
            I32,
            NO_ORIGIN,
        );
        let stay = b.op(
            h2,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: next_cnt,
                r: p2,
                ty: I32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            h2,
            RTerm::Switch {
                scrut: stay,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::new(1, BlockTarget::new(h2, vec![p2, next_cnt]))],
                default: BlockTarget::new(h1, vec![p2, next_cnt]),
            },
        );
        b.terminate(exit, RTerm::Return(Some(p1)));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre-dce mutual phi verifies");
        assert!(run(&mut func, &tbl));
        func.verify(&tbl).expect("post-dce mutual phi verifies");
        assert_eq!(
            func.blocks[h1].params.len(),
            1,
            "h1 invariant p1 must collapse"
        );
        assert_eq!(
            func.blocks[h2].params.len(),
            1,
            "h2 invariant p2 must collapse"
        );
    }

    // 3. Negative (fail-closed): merge block with a side-effecting op MUST NOT jump-thread!
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 9912,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![I32, I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let x = b.param(I32, NO_ORIGIN);
        let sel = b.param(I32, NO_ORIGIN);
        let merge = b.block();
        let arm0 = b.block();
        let arm1 = b.block();
        let c10 = b.op(entry, constant(10), I32, NO_ORIGIN);
        let c20 = b.op(entry, constant(20), I32, NO_ORIGIN);
        let tag = b.block_param(merge, I32, NO_ORIGIN);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: sel,
                scrut_ty: I32,
                cases: vec![
                    SwitchCase::new(0, BlockTarget::new(merge, vec![c10])),
                    SwitchCase::new(1, BlockTarget::new(merge, vec![c20])),
                ],
                default: BlockTarget::new(merge, vec![x]),
            },
        );
        // Side-effecting call inside `merge` blocks jump-threading!
        b.effect(
            merge,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 9913,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(9913),
                },
                args: vec![x],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(
            merge,
            RTerm::Switch {
                scrut: tag,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(10, arm0)],
                default: BlockTarget::bare(arm1),
            },
        );
        b.terminate(arm0, RTerm::Return(Some(c10)));
        b.terminate(arm1, RTerm::Return(Some(x)));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre-dce neg merge verifies");
        let mut witnesses = Vec::new();
        let threaded_direct = FuncMut::track(&mut func, |fm| {
            super::jump_thread::thread_constant_param_switches(
                fm,
                &tbl,
                &mut witnesses,
                &mut CfgCache::new(),
                &mut RoundCache::new(),
            )
        })
        .0;
        assert!(
            !threaded_direct && witnesses.is_empty(),
            "thread_constant_param_switches must directly refuse non-empty side-effecting merge"
        );
        assert!(
            !run_with(&mut func, &tbl, &Options::default(), &mut witnesses),
            "non-empty merge block with side-effecting call must fail closed"
        );
        assert!(witnesses.is_empty(), "fail-closed merge emits no witnesses");
        func.verify(&tbl).expect("post-dce neg merge verifies");
        assert!(
            func.blocks[merge]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Call { .. }))
                && matches!(func.blocks[merge].term, RTerm::Switch { .. }),
            "non-empty merge block with side-effecting call must preserve its Call and Switch"
        );
    }
}

#[test]
fn wave6_dce_sweeps_pure_rc_deref_and_preserves_rc_clone_drop() {
    use mires_object::jir::semantic::{CallSemantic, StandardOperation};
    use mires_object::jir::types::{JsShape, PointerForm};

    const UNIT: TypeId = TypeId(2);
    let mut tbl = table();
    let sized = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap());
    let rc_ty = TypeId(10);
    let ref_rc = TypeId(11);
    let ref_i32 = TypeId(12);
    tbl.insert(TypeDescriptor {
        id: UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::MIN),
        js: JsFacts::plain(UNIT),
    });
    tbl.insert(TypeDescriptor {
        id: rc_ty,
        name: None,
        kind: TypeKind::Tuple(vec![I32]),
        layout: sized,
        js: JsFacts::plain(rc_ty),
    });
    tbl.insert(TypeDescriptor {
        id: ref_rc,
        name: None,
        kind: TypeKind::Reference {
            pointee: rc_ty,
            mutable: false,
        },
        layout: sized,
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(ref_rc)
        },
    });
    tbl.insert(TypeDescriptor {
        id: ref_i32,
        name: None,
        kind: TypeKind::Reference {
            pointee: I32,
            mutable: false,
        },
        layout: sized,
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..JsFacts::plain(ref_i32)
        },
    });

    let mk_item = |h| ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: h,
        },
        instantiation: 0,
    };

    // 1. Positive: dead `RcDeref` and `NativeRcDeref` + feeding `BorrowView` are swept cleanly!
    {
        let mut b = FuncBuilder::new(
            mk_item(9920),
            Signature {
                arguments: vec![rc_ty, I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let rc = b.param(rc_ty, NO_ORIGIN);
        let x = b.param(I32, NO_ORIGIN);
        let c = b.cell(rc_ty, true, NO_ORIGIN);
        b.effect(e, OpKind::CellAlloc(c), NO_ORIGIN);
        b.effect(e, OpKind::CellStore { cell: c, v: rc }, NO_ORIGIN);
        let bv1 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c),
                path: Vec::new(),
                mutable: false,
            },
            ref_rc,
            NO_ORIGIN,
        );
        let _dead_rc = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(9921),
                    link_name: StrId(9921),
                },
                args: vec![bv1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
            },
            ref_i32,
            NO_ORIGIN,
        );
        let bv2 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c),
                path: Vec::new(),
                mutable: false,
            },
            ref_rc,
            NO_ORIGIN,
        );
        let _dead_native = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(9922),
                    link_name: StrId(9922),
                },
                args: vec![bv2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
            },
            ref_i32,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(x)));
        let mut func = b.finish();
        func.verify(&tbl).expect("pre verify dead RcDeref");
        let mut witnesses = Vec::new();
        assert!(run_with(
            &mut func,
            &tbl,
            &Options::default(),
            &mut witnesses
        ));
        func.verify(&tbl).expect("post verify dead RcDeref");
        for w in &witnesses {
            w.check(&tbl).expect("dead RcDeref witness checks");
        }
        assert!(
            func.blocks[e].plain_ops.is_empty(),
            "dead RcDeref, NativeRcDeref, and feeding BorrowViews must all be swept: {:?}",
            func.blocks[e].plain_ops
        );
    }

    // 2. Negative (fail-closed): unused `RcClone` and `RcDrop` MUST NOT be swept by DCE!
    {
        let mut b = FuncBuilder::new(
            mk_item(9923),
            Signature {
                arguments: vec![ref_rc, I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let r = b.param(ref_rc, NO_ORIGIN);
        let x = b.param(I32, NO_ORIGIN);
        let _clone = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(9924),
                    link_name: StrId(9924),
                },
                args: vec![r],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcClone),
            },
            rc_ty,
            NO_ORIGIN,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(9925),
                    link_name: StrId(9925),
                },
                args: vec![r],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDrop),
            },
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(x)));
        let mut func = b.finish();
        func.verify(&tbl).expect("pre verify RcClone/RcDrop");
        let mut witnesses = Vec::new();
        let _ = run_with(&mut func, &tbl, &Options::default(), &mut witnesses);
        func.verify(&tbl).expect("post verify RcClone/RcDrop");
        let call_count = func.blocks[e]
            .plain_ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::Call { .. }))
            .count();
        assert_eq!(
            call_count, 2,
            "SOUNDNESS: RcClone and RcDrop have refcount side effects and must never be swept"
        );
    }
}

#[test]
fn wave6_const_param_jump_thread_through_empty_single_pred_goto_trampoline() {
    const BOOL: TypeId = TypeId(2);
    let mut tbl = table();
    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: JsFacts::plain(BOOL),
    });

    let mk_item = |h| ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: h,
        },
        instantiation: 0,
    };

    // 1. Positive (`match_nodes` `BB7 -> Goto(BB3)` shape, with 2-hop empty trampoline chain):
    //    `hdr(p_c, p_d)` branches into `bb7(tag, c, d)` which jumps via empty single-pred
    //    `Goto(bb8, []) -> Goto(bb3, [])` where `bb3` holds `Switch(tag)`.
    //    Must contract the trampoline, thread constant tags with valid `ClosedWitness::BranchFold`,
    //    and collapse loop-invariant `p_c`!
    {
        let mut b = FuncBuilder::new(
            mk_item(9930),
            Signature {
                arguments: vec![I32, I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let init_c = b.param(I32, NO_ORIGIN);
        let n = b.param(I32, NO_ORIGIN);
        let c0 = b.op(entry, constant(0), I32, NO_ORIGIN);
        let c1 = b.op(entry, constant(1), I32, NO_ORIGIN);
        let c2 = b.op(entry, constant(2), I32, NO_ORIGIN);

        let hdr = b.block();
        let p_c = b.block_param(hdr, I32, NO_ORIGIN);
        let p_d = b.block_param(hdr, I32, NO_ORIGIN);
        let bb7 = b.block();
        let tag = b.block_param(bb7, I32, NO_ORIGIN);
        let m_c = b.block_param(bb7, I32, NO_ORIGIN);
        let m_d = b.block_param(bb7, I32, NO_ORIGIN);
        let bb8 = b.block();
        let bb3 = b.block();
        let step = b.block();
        let exit_done = b.block();
        let exit_miss = b.block();

        b.terminate(entry, RTerm::Goto(BlockTarget::new(hdr, vec![init_c, c0])));
        let done = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: p_d,
                r: n,
                ty: I32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::new(
                    1,
                    BlockTarget::new(bb7, vec![c1, p_c, p_d]),
                )],
                default: BlockTarget::bare(step),
            },
        );
        let next_d = b.op(
            step,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: p_d,
                r: c1,
                ty: I32,
            },
            I32,
            NO_ORIGIN,
        );
        let keep = b.op(
            step,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: next_d,
                r: n,
                ty: I32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            step,
            RTerm::Switch {
                scrut: keep,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::new(
                    1,
                    BlockTarget::new(bb7, vec![c0, p_c, next_d]),
                )],
                default: BlockTarget::new(bb7, vec![c2, c0, next_d]),
            },
        );
        // Empty 2-hop single-predecessor Goto trampoline chain: `bb7 -> bb8 -> bb3: Switch(tag)`.
        b.terminate(bb7, RTerm::Goto(BlockTarget::bare(bb8)));
        b.terminate(bb8, RTerm::Goto(BlockTarget::bare(bb3)));
        b.terminate(
            bb3,
            RTerm::Switch {
                scrut: tag,
                scrut_ty: I32,
                cases: vec![
                    SwitchCase::new(0, BlockTarget::new(hdr, vec![m_c, m_d])),
                    SwitchCase::bare(1, exit_done),
                ],
                default: BlockTarget::bare(exit_miss),
            },
        );
        let res = b.op(
            exit_done,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: p_c,
                r: p_d,
                ty: I32,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(exit_done, RTerm::Return(Some(res)));
        b.terminate(exit_miss, RTerm::Return(Some(c0)));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre verify trampoline thread");
        let mut witnesses = Vec::new();
        assert!(run_with(
            &mut func,
            &tbl,
            &Options::default(),
            &mut witnesses
        ));
        func.verify(&tbl).expect("post verify trampoline thread");
        assert!(
            !witnesses.is_empty(),
            "trampoline tag threading must emit BranchFold witnesses"
        );
        for w in &witnesses {
            w.check(&tbl).expect("trampoline BranchFold witness checks");
        }
        assert_eq!(
            func.blocks[hdr].params.len(),
            1,
            "loop-invariant `p_c` must collapse once empty Goto trampoline is threaded"
        );
    }

    // 2. Negative (fail-closed): multi-predecessor `bb3` (second predecessor from `entry`)
    //    MUST NOT contract `bb7 -> bb3`!
    {
        let mut b = FuncBuilder::new(
            mk_item(9931),
            Signature {
                arguments: vec![I32, BOOL],
                result: I32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let x = b.param(I32, NO_ORIGIN);
        let sel = b.param(BOOL, NO_ORIGIN);
        let c0 = b.op(entry, constant(0), I32, NO_ORIGIN);
        let c1 = b.op(entry, constant(1), I32, NO_ORIGIN);
        let bb7 = b.block();
        let tag = b.block_param(bb7, I32, NO_ORIGIN);
        let bb3 = b.block();
        let a0 = b.block();
        let a1 = b.block();
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: sel,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::new(1, BlockTarget::new(bb7, vec![c0]))],
                default: BlockTarget::new(bb7, vec![c1]),
            },
        );
        b.terminate(bb7, RTerm::Goto(BlockTarget::bare(bb3)));
        // Add a side-effecting call in `bb3` before `Switch(tag)` to test side-effect refusal.
        b.effect(
            bb3,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(9932),
                    link_name: StrId(9932),
                },
                args: vec![x],
                track_caller: CallerLocation::None,
                semantic: mires_object::jir::semantic::CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(
            bb3,
            RTerm::Switch {
                scrut: tag,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(0, a0)],
                default: BlockTarget::bare(a1),
            },
        );
        b.terminate(a0, RTerm::Return(Some(c0)));
        b.terminate(a1, RTerm::Return(Some(x)));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre verify neg trampoline");
        let mut witnesses = Vec::new();
        let threaded = FuncMut::track(&mut func, |fm| {
            super::jump_thread::thread_constant_param_switches(
                fm,
                &tbl,
                &mut witnesses,
                &mut CfgCache::new(),
                &mut RoundCache::new(),
            )
        })
        .0;
        assert!(
            !threaded && witnesses.is_empty(),
            "SOUNDNESS: non-empty side-effecting bb3 behind Goto trampoline MUST NOT contract/thread"
        );
        func.verify(&tbl).expect("post verify neg trampoline");
        assert!(
            matches!(func.blocks[bb7].term, RTerm::Goto(_))
                && matches!(func.blocks[bb3].term, RTerm::Switch { .. }),
            "refused trampoline must leave bb7 Goto and bb3 Switch untouched"
        );
    }

    // 3. Negative (fail-closed): `bb3` with >1 predecessor (`entry` also jumps to `bb3` with
    //    `Switch(x)`) MUST NOT contract `bb7 -> bb3`!
    {
        let mut b = FuncBuilder::new(
            mk_item(9933),
            Signature {
                arguments: vec![I32, BOOL],
                result: I32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let x = b.param(I32, NO_ORIGIN);
        let sel = b.param(BOOL, NO_ORIGIN);
        let c0 = b.op(entry, constant(0), I32, NO_ORIGIN);
        let c1 = b.op(entry, constant(1), I32, NO_ORIGIN);
        let bb7 = b.block();
        let _p = b.block_param(bb7, I32, NO_ORIGIN);
        let bb3 = b.block();
        let a0 = b.block();
        let a1 = b.block();
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: sel,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::new(1, BlockTarget::new(bb7, vec![c0]))],
                default: BlockTarget::bare(bb3),
            },
        );
        b.terminate(bb7, RTerm::Goto(BlockTarget::bare(bb3)));
        b.terminate(
            bb3,
            RTerm::Switch {
                scrut: x,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(0, a0)],
                default: BlockTarget::bare(a1),
            },
        );
        b.terminate(a0, RTerm::Return(Some(c0)));
        b.terminate(a1, RTerm::Return(Some(c1)));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre verify multi-pred trampoline");
        let mut witnesses = Vec::new();
        let threaded = FuncMut::track(&mut func, |fm| {
            super::jump_thread::thread_constant_param_switches(
                fm,
                &tbl,
                &mut witnesses,
                &mut CfgCache::new(),
                &mut RoundCache::new(),
            )
        })
        .0;
        assert!(
            !threaded && witnesses.is_empty(),
            "SOUNDNESS: multi-predecessor bb3 MUST NOT be contracted into bb7"
        );
        assert!(matches!(func.blocks[bb3].term, RTerm::Switch { .. }));
    }
}

#[test]
fn wave7_single_pred_agg_handoff_collapses_and_fails_closed() {
    use crate::jir::types::{FieldDescriptor, FieldKey};
    use std::num::NonZeroU64;

    // Tasks 1 & 2a: single-predecessor `Goto(bb1, [agg])` where `agg = Aggregate(...)` is defined
    // in the sole predecessor and `bb1(p)` moves or borrows `p` collapses `p -> agg`, while a
    // moved param defined outside the sole predecessor or used by an ordinary Call fails closed.
    const BOOL: TypeId = TypeId(2);
    const WRAP: TypeId = TypeId(741);
    const REF_WRAP: TypeId = TypeId(742);
    let desc = |id: TypeId, kind: TypeKind, layout: LayoutFacts, js: JsFacts| TypeDescriptor {
        id,
        name: None,
        kind,
        layout,
        js,
    };
    let mk_item = |h: u64| ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: h,
        },
        instantiation: 0,
    };
    let mut tbl = table();
    tbl.insert(desc(
        BOOL,
        TypeKind::Bool,
        LayoutFacts::sized(1, NonZeroU64::MIN),
        JsFacts::plain(BOOL),
    ));
    tbl.insert(desc(
        WRAP,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 741,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: I32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        JsFacts {
            is_indirect: true,
            ..JsFacts::plain(WRAP)
        },
    ));
    tbl.insert(desc(
        REF_WRAP,
        TypeKind::Reference {
            pointee: WRAP,
            mutable: true,
        },
        LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        JsFacts::plain(REF_WRAP),
    ));

    // 1. Positive: `entry` defines `agg = Aggregate(WRAP, [x])`, jumps to `bb1(p)` which borrows `p`.
    {
        let mut b = FuncBuilder::new(
            mk_item(9941),
            Signature {
                arguments: vec![I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let x = b.param(I32, NO_ORIGIN);
        let bb1 = b.block();
        let agg = b.op(
            entry,
            OpKind::Aggregate {
                ty: WRAP,
                variant: 0,
                active_field: None,
                fields: vec![x],
            },
            WRAP,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Goto(BlockTarget::new(bb1, vec![agg])));
        let p = b.block_param(bb1, WRAP, NO_ORIGIN);
        let bv = b.op(
            bb1,
            OpKind::BorrowView {
                root: Root::Value(p),
                path: Vec::new(),
                mutable: true,
            },
            REF_WRAP,
            NO_ORIGIN,
        );
        let d = b.op(bb1, OpKind::Deref(bv), WRAP, NO_ORIGIN);
        let out = b.op(
            bb1,
            OpKind::Field {
                base: d,
                variant: None,
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(bb1, RTerm::Return(Some(out)));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre agg handoff verify");
        let mut witnesses = Vec::new();
        assert!(run_with(
            &mut func,
            &tbl,
            &Options::default(),
            &mut witnesses
        ));
        func.verify(&tbl).expect("post agg handoff verify");
        assert!(
            func.blocks.iter().skip(1).all(|blk| blk.params.is_empty()),
            "single-pred Aggregate handoff param must be eliminated:\n{func:#?}"
        );
    }

    // 2. Negative (fail-closed): `agg` defined in `entry` OUTSIDE a loop `lp -> bb1(p)` where
    //    `bb1` moves `p` MUST NOT replace `p` with `agg` (would move `agg` on every iteration).
    {
        let mut b = FuncBuilder::new(
            mk_item(9942),
            Signature {
                arguments: vec![I32, BOOL],
                result: WRAP,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let x = b.param(I32, NO_ORIGIN);
        let cond = b.param(BOOL, NO_ORIGIN);
        let lp = b.block();
        let bb1 = b.block();
        let exit = b.block();
        let agg = b.op(
            entry,
            OpKind::Aggregate {
                ty: WRAP,
                variant: 0,
                active_field: None,
                fields: vec![x],
            },
            WRAP,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(lp)));
        b.terminate(
            lp,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::new(1, BlockTarget::new(bb1, vec![agg]))],
                default: BlockTarget::bare(exit),
            },
        );
        let p = b.block_param(bb1, WRAP, NO_ORIGIN);
        let m = b.op(bb1, OpKind::Move(p), WRAP, NO_ORIGIN);
        let _ = m;
        b.terminate(bb1, RTerm::Goto(BlockTarget::bare(lp)));
        b.terminate(exit, RTerm::Return(Some(agg)));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre outer agg loop verify");
        let mut witnesses = Vec::new();
        let _ = run_with(&mut func, &tbl, &Options::default(), &mut witnesses);
        func.verify(&tbl).expect("post outer agg loop verify");
        assert!(
            func.blocks
                .iter()
                .flat_map(|blk| blk.plain_ops.iter())
                .all(|op| !matches!(op.kind, OpKind::Move(src) if src == agg)),
            "SOUNDNESS: outer agg MUST NOT be substituted into a Move inside a loop"
        );
    }
}

#[test]
fn wave7_normalize_null_niche_nested_eq_switches_hoists_deref_field_in_two_loops() {
    use crate::jir::types::{
        FieldDescriptor, FieldKey, SpecializedEnumRepr, VariantDescriptor, WireEnumRepr,
    };
    use std::num::NonZeroU64;

    // Task 3 (`preact` `find_matching_index`): nested `Switch(Discriminant(a_key))` where BOTH
    // `none_bb` and `some_bb` load `o.key` via `Deref(o) -> Field(key)` (or `BorrowView + Deref`),
    // appearing twice in the same function (backward + forward scan loops).
    const BOOL: TypeId = TypeId(2);
    const U8: TypeId = TypeId(3);
    const OPT_KEY: TypeId = TypeId(751);
    const NODE_TY: TypeId = TypeId(752);
    const REF_NODE: TypeId = TypeId(753);

    let desc = |id: TypeId, kind: TypeKind, layout: LayoutFacts, js: JsFacts| TypeDescriptor {
        id,
        name: None,
        kind,
        layout,
        js,
    };
    let mk_item = |h: u64| ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: h,
        },
        instantiation: 0,
    };

    let mut tbl = table();
    tbl.insert(desc(
        BOOL,
        TypeKind::Bool,
        LayoutFacts::sized(1, NonZeroU64::MIN),
        JsFacts::plain(BOOL),
    ));
    tbl.insert(desc(
        U8,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        LayoutFacts::sized(1, NonZeroU64::MIN),
        JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W8,
            }),
            ..JsFacts::plain(U8)
        },
    ));

    let mut opt_js = JsFacts::plain(OPT_KEY);
    opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    tbl.insert(desc(
        OPT_KEY,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 751,
            },
            args: vec![I32],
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
                        name: StrId(1),
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: I32,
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
        LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
        opt_js,
    ));
    tbl.set_specialized_enum_repr(
        OPT_KEY,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );
    tbl.insert(desc(
        NODE_TY,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 752,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: OPT_KEY,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: OPT_KEY,
                        offset: 8,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        LayoutFacts::sized(16, NonZeroU64::new(4).unwrap()),
        JsFacts {
            is_indirect: true,
            ..JsFacts::plain(NODE_TY)
        },
    ));
    tbl.insert(desc(
        REF_NODE,
        TypeKind::Reference {
            pointee: NODE_TY,
            mutable: false,
        },
        LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        JsFacts::plain(REF_NODE),
    ));

    let build_nested = |hash: u64, mismatch_field: bool| {
        let mut b = FuncBuilder::new(
            mk_item(hash),
            Signature {
                arguments: vec![OPT_KEY, REF_NODE],
                result: BOOL,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let a_key = b.param(OPT_KEY, NO_ORIGIN);
        let o_ref = b.param(REF_NODE, NO_ORIGIN);
        let none_bb = b.block();
        let some_bb = b.block();
        let inner_some = b.block();
        let false_bb = b.block();
        let join = b.block();

        let da = b.op(e, OpKind::Discriminant(a_key), U8, NO_ORIGIN);
        b.terminate(
            e,
            RTerm::Switch {
                scrut: da,
                scrut_ty: U8,
                cases: vec![SwitchCase::bare(0, none_bb)],
                default: BlockTarget::bare(some_bb),
            },
        );

        let dn0 = b.op(none_bb, OpKind::Deref(o_ref), NODE_TY, NO_ORIGIN);
        let bk0 = b.op(
            none_bb,
            OpKind::Field {
                base: dn0,
                variant: None,
                field: 0,
            },
            OPT_KEY,
            NO_ORIGIN,
        );
        let db0 = b.op(none_bb, OpKind::Discriminant(bk0), U8, NO_ORIGIN);
        let c0 = b.op(
            none_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            U8,
            NO_ORIGIN,
        );
        let eq0 = b.op(
            none_bb,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: db0,
                r: c0,
                ty: U8,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(none_bb, RTerm::Goto(BlockTarget::new(join, vec![eq0])));

        let dn1 = b.op(some_bb, OpKind::Deref(o_ref), NODE_TY, NO_ORIGIN);
        let bk1 = b.op(
            some_bb,
            OpKind::Field {
                base: dn1,
                variant: None,
                field: if mismatch_field { 1 } else { 0 },
            },
            OPT_KEY,
            NO_ORIGIN,
        );
        let db1 = b.op(some_bb, OpKind::Discriminant(bk1), U8, NO_ORIGIN);
        b.terminate(
            some_bb,
            RTerm::Switch {
                scrut: db1,
                scrut_ty: U8,
                cases: vec![SwitchCase::bare(0, false_bb)],
                default: BlockTarget::bare(inner_some),
            },
        );

        let cf = b.op(
            false_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(false_bb, RTerm::Goto(BlockTarget::new(join, vec![cf])));

        let va = b.op(
            inner_some,
            OpKind::Field {
                base: a_key,
                variant: Some(1),
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        let vb = b.op(
            inner_some,
            OpKind::Field {
                base: bk1,
                variant: Some(1),
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        let veq = b.op(
            inner_some,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: va,
                r: vb,
                ty: I32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(inner_some, RTerm::Goto(BlockTarget::new(join, vec![veq])));

        let out = b.block_param(join, BOOL, NO_ORIGIN);
        b.terminate(join, RTerm::Return(Some(out)));
        b.finish()
    };

    // Positive: matching `Deref(o_ref).field(0)` in both arms hoists into `bb_a` and forms `da == db`.
    let mut f_ok = build_nested(9951, false);
    f_ok.verify(&tbl).expect("pre deref-field nested eq");
    let mut witnesses = Vec::new();
    assert!(run_with(
        &mut f_ok,
        &tbl,
        &Options::default(),
        &mut witnesses
    ));
    f_ok.verify(&tbl).expect("post deref-field nested eq");
    assert!(
        f_ok.blocks[FuncBuilder::ENTRY].plain_ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    ty,
                    ..
                } if ty == U8
            )
        }),
        "matching Deref(o_ref).key nested switches must normalize to Discr == Discr:\n{f_ok:#?}"
    );

    // Negative (fail-closed): mismatched fields (`field 0` vs `field 1`) MUST NOT normalize!
    let mut f_bad = build_nested(9952, true);
    f_bad.verify(&tbl).expect("pre mismatched field nested eq");
    let mut w_bad = Vec::new();
    let _ = run_with(&mut f_bad, &tbl, &Options::default(), &mut w_bad);
    f_bad.verify(&tbl).expect("post mismatched field nested eq");
    assert!(
        !f_bad.blocks[FuncBuilder::ENTRY].plain_ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    ty,
                    ..
                } if ty == U8
            )
        }),
        "SOUNDNESS: mismatched fields in none_bb vs some_bb MUST NOT normalize:\n{f_bad:#?}"
    );
}

#[test]
fn wave7_const_discriminant_folds_freeze_agg_with_shared_borrow_and_fails_closed() {
    use crate::jir::types::{FieldDescriptor, FieldKey, VariantDescriptor, WireEnumRepr};
    use std::num::NonZeroU64;

    // Task 5 (`preact` `set_property`): `let inner = Text::Static(0); let outer = Value::Text(inner);
    // call(&outer); switch(Discr(outer)) { 1 => switch(Discr(Field(outer, 1, 0))) ... }` folds
    // BOTH discriminants and collapses the dead drop switch when `Freeze` + shared-borrowed only,
    // while strictly failing closed for `UnsafeCell`, `mutable: true` borrows, or raw pointer casts.
    let mut interns = crate::jir::interns::Interns::new();
    const T_U8: TypeId = TypeId(1);
    const T_I32: TypeId = TypeId(2);
    const T_TEXT: TypeId = TypeId(3);
    const T_VAL: TypeId = TypeId(4);
    const T_REF_VAL: TypeId = TypeId(5);
    const T_MUT_VAL: TypeId = TypeId(6);
    const T_RAW_VAL: TypeId = TypeId(7);
    const T_UCELL: TypeId = TypeId(8);
    const T_CELL_ENUM: TypeId = TypeId(9);
    const T_REF_CELL_ENUM: TypeId = TypeId(10);

    let s_text = interns.intern_str("Text");
    let s_val = interns.intern_str("Value");
    let s_uc = interns.intern_str("UnsafeCell");
    let s_ce = interns.intern_str("CellEnum");
    let s_v0 = interns.intern_str("V0");
    let s_v1 = interns.intern_str("V1");
    let s_sink = interns.intern_str("assign_shared");

    let desc = |id: TypeId, kind: TypeKind, layout: LayoutFacts, js: JsFacts| TypeDescriptor {
        id,
        name: None,
        kind,
        layout,
        js,
    };
    let mk_item = |h: u64| ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: h,
        },
        instantiation: 0,
    };

    let mk_int = |id: TypeId, signed: bool, width: IntWidth| {
        desc(
            id,
            TypeKind::Integer { signed, width },
            LayoutFacts::sized(
                u64::from(width.bytes()),
                NonZeroU64::new(u64::from(width.bytes())).unwrap(),
            ),
            JsFacts {
                shape: JsShape::Int(IntFacts { signed, width }),
                ..JsFacts::plain(id)
            },
        )
    };
    interns.types.insert(mk_int(T_U8, false, IntWidth::W8));
    interns.types.insert(mk_int(T_I32, true, IntWidth::W32));

    let mk_two_enum = |id: TypeId, hash: u64, name: StrId, payload_ty: TypeId| {
        let mut jf = JsFacts::plain(id);
        jf.is_indirect = true;
        jf.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        let mut d = desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_v0,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: T_I32,
                                offset: 4,
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_v1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: payload_ty,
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
            LayoutFacts::sized(16, NonZeroU64::new(4).unwrap()),
            jf,
        );
        d.name = Some(name);
        d
    };
    interns
        .types
        .insert(mk_two_enum(T_TEXT, 761, s_text, T_I32));
    interns.types.insert(mk_two_enum(T_VAL, 762, s_val, T_TEXT));
    interns.types.insert(desc(
        T_REF_VAL,
        TypeKind::Reference {
            pointee: T_VAL,
            mutable: false,
        },
        LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        JsFacts::plain(T_REF_VAL),
    ));
    interns.types.insert(desc(
        T_MUT_VAL,
        TypeKind::Reference {
            pointee: T_VAL,
            mutable: true,
        },
        LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        JsFacts::plain(T_MUT_VAL),
    ));
    interns.types.insert(desc(
        T_RAW_VAL,
        TypeKind::RawPointer {
            pointee: T_VAL,
            mutable: false,
        },
        LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        JsFacts::plain(T_RAW_VAL),
    ));
    let mut uc_desc = desc(
        T_UCELL,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 763,
            },
            args: vec![T_I32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_uc,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: T_I32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        JsFacts::plain(T_UCELL),
    );
    uc_desc.name = Some(s_uc);
    interns.types.insert(uc_desc);
    interns
        .types
        .insert(mk_two_enum(T_CELL_ENUM, 764, s_ce, T_UCELL));
    interns.types.insert(desc(
        T_REF_CELL_ENUM,
        TypeKind::Reference {
            pointee: T_CELL_ENUM,
            mutable: false,
        },
        LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        JsFacts::plain(T_REF_CELL_ENUM),
    ));
    let tbl = interns.types.clone();

    #[derive(Clone, Copy)]
    enum Mode {
        FreezeShared,
        MutBorrow,
        RawCast,
        UnsafeCellShared,
    }

    let build_drop_switch = |hash: u64, mode: Mode| {
        let mut b = FuncBuilder::new(
            mk_item(hash),
            Signature {
                arguments: vec![T_I32],
                result: T_I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let x = b.param(T_I32, NO_ORIGIN);
        let arm1 = b.block();
        let arm_inner0 = b.block();
        let arm_dead = b.block();

        let (outer_ty, outer_val) = match mode {
            Mode::UnsafeCellShared => {
                let uc = b.op(
                    e,
                    OpKind::Aggregate {
                        ty: T_UCELL,
                        variant: 0,
                        active_field: None,
                        fields: vec![x],
                    },
                    T_UCELL,
                    NO_ORIGIN,
                );
                let ce = b.op(
                    e,
                    OpKind::Aggregate {
                        ty: T_CELL_ENUM,
                        variant: 1,
                        active_field: None,
                        fields: vec![uc],
                    },
                    T_CELL_ENUM,
                    NO_ORIGIN,
                );
                let bv = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Value(ce),
                        path: Vec::new(),
                        mutable: false,
                    },
                    T_REF_CELL_ENUM,
                    NO_ORIGIN,
                );
                b.effect(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(9990),
                            link_name: s_sink,
                        },
                        args: vec![bv],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    NO_ORIGIN,
                );
                (T_CELL_ENUM, ce)
            }
            Mode::FreezeShared | Mode::MutBorrow | Mode::RawCast => {
                let inner = b.op(
                    e,
                    OpKind::Aggregate {
                        ty: T_TEXT,
                        variant: 0,
                        active_field: None,
                        fields: vec![x],
                    },
                    T_TEXT,
                    NO_ORIGIN,
                );
                let outer = b.op(
                    e,
                    OpKind::Aggregate {
                        ty: T_VAL,
                        variant: 1,
                        active_field: None,
                        fields: vec![inner],
                    },
                    T_VAL,
                    NO_ORIGIN,
                );
                let bv = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Value(outer),
                        path: Vec::new(),
                        mutable: matches!(mode, Mode::MutBorrow),
                    },
                    if matches!(mode, Mode::MutBorrow) {
                        T_MUT_VAL
                    } else {
                        T_REF_VAL
                    },
                    NO_ORIGIN,
                );
                let call_arg = if matches!(mode, Mode::RawCast) {
                    b.op(
                        e,
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: bv,
                            from: T_REF_VAL,
                            to: T_RAW_VAL,
                        },
                        T_RAW_VAL,
                        NO_ORIGIN,
                    )
                } else {
                    bv
                };
                b.effect(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(9991),
                            link_name: s_sink,
                        },
                        args: vec![call_arg],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    NO_ORIGIN,
                );
                (T_VAL, outer)
            }
        };

        let d_out = b.op(e, OpKind::Discriminant(outer_val), T_U8, NO_ORIGIN);
        b.terminate(
            e,
            RTerm::Switch {
                scrut: d_out,
                scrut_ty: T_U8,
                cases: vec![SwitchCase::bare(1, arm1)],
                default: BlockTarget::bare(arm_dead),
            },
        );
        if outer_ty == T_VAL {
            let s = b.op(
                arm1,
                OpKind::Field {
                    base: outer_val,
                    variant: Some(1),
                    field: 0,
                },
                T_TEXT,
                NO_ORIGIN,
            );
            let d_in = b.op(arm1, OpKind::Discriminant(s), T_U8, NO_ORIGIN);
            b.terminate(
                arm1,
                RTerm::Switch {
                    scrut: d_in,
                    scrut_ty: T_U8,
                    cases: vec![SwitchCase::bare(0, arm_inner0)],
                    default: BlockTarget::bare(arm_dead),
                },
            );
        } else {
            b.terminate(arm1, RTerm::Goto(BlockTarget::bare(arm_inner0)));
        }
        let c1 = b.op(arm_inner0, constant(1), T_I32, NO_ORIGIN);
        b.terminate(arm_inner0, RTerm::Return(Some(c1)));
        let c9 = b.op(arm_dead, constant(9), T_I32, NO_ORIGIN);
        b.terminate(arm_dead, RTerm::Return(Some(c9)));
        b.finish()
    };

    // 1. Positive: Freeze aggregate with shared borrow folds BOTH switches and produces valid witnesses!
    let mut f_ok = build_drop_switch(9961, Mode::FreezeShared);
    f_ok.verify(&tbl).expect("pre freeze drop switch");
    let mut witnesses = Vec::new();
    assert!(run_with_interns(
        &mut f_ok,
        &tbl,
        &interns,
        &Options::default(),
        &mut witnesses
    ));
    f_ok.verify(&tbl).expect("post freeze drop switch");
    for w in &witnesses {
        w.check(&tbl)
            .expect("all branch-fold witnesses must verify cleanly under strict checking");
    }
    assert!(
        !f_ok
            .blocks
            .iter()
            .any(|blk| matches!(blk.term, RTerm::Switch { .. })),
        "both outer and inner constant drop switches must collapse completely:\n{f_ok:#?}"
    );
    assert!(
        f_ok.blocks.iter().any(|blk| {
            blk.plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Const(ConstTree::Scalar { bits: 1, .. })))
        }) && !f_ok.blocks.iter().any(|blk| {
            blk.plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Const(ConstTree::Scalar { bits: 9, .. })))
        }),
        "folded Freeze drop switch must take variant 1 -> inner variant 0 (return 1, not 9):\n{f_ok:#?}"
    );

    // 2. Negatives (fail-closed): mutable borrow, raw pointer cast, or UnsafeCell MUST keep Switch!
    for (hash, label, mode) in [
        (9962, "mutable borrow", Mode::MutBorrow),
        (9963, "raw pointer cast", Mode::RawCast),
        (9964, "UnsafeCell enum", Mode::UnsafeCellShared),
    ] {
        let mut f_bad = build_drop_switch(hash, mode);
        f_bad.verify(&tbl).expect("pre negative verify");
        let mut w_bad = Vec::new();
        let _ = run_with_interns(&mut f_bad, &tbl, &interns, &Options::default(), &mut w_bad);
        f_bad.verify(&tbl).expect("post negative verify");
        assert!(
            f_bad
                .blocks
                .iter()
                .any(|blk| matches!(blk.term, RTerm::Switch { .. })),
            "SOUNDNESS: {label} MUST NOT fold constant discriminant switch:\n{f_bad:#?}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers positive and fail-closed negative cases for shared-borrow CFG joins, variant-payload drop borrows, and single-store Freeze cells"
)]
fn wave7b_const_discr_folds_shared_borrow_across_cfg_join_drop_borrow_and_cell() {
    use crate::jir::types::{FieldDescriptor, FieldKey, VariantDescriptor, WireEnumRepr};
    use std::num::NonZeroU64;

    const T_U8: TypeId = TypeId(10);
    const T_BOOL: TypeId = TypeId(11);
    const T_I32: TypeId = TypeId(12);
    const T_VAL: TypeId = TypeId(13);
    const T_REF_VAL: TypeId = TypeId(14);
    const T_MUT_VAL: TypeId = TypeId(15);
    const T_MUT_I32: TypeId = TypeId(16);
    const T_RAW_I32: TypeId = TypeId(17);

    let mut interns = crate::jir::interns::Interns::new();
    let s_v0 = interns.intern_str("V0");
    let s_v1 = interns.intern_str("V1");
    let s_val = interns.intern_str("test::Val");
    let s_sink = interns.intern_str("test::sink");
    let desc = |id: TypeId, kind: TypeKind, layout: LayoutFacts, js: JsFacts| TypeDescriptor {
        id,
        name: None,
        kind,
        layout,
        js,
    };
    let mk_item = |h: u64| ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: h,
        },
        instantiation: 0,
    };

    let mk_int = |id: TypeId, signed: bool, width: IntWidth| {
        desc(
            id,
            TypeKind::Integer { signed, width },
            LayoutFacts::sized(
                u64::from(width.bytes()),
                NonZeroU64::new(u64::from(width.bytes())).unwrap(),
            ),
            JsFacts {
                shape: JsShape::Int(IntFacts { signed, width }),
                ..JsFacts::plain(id)
            },
        )
    };
    interns.types.insert(mk_int(T_U8, false, IntWidth::W8));
    interns.types.insert(desc(
        T_BOOL,
        TypeKind::Bool,
        LayoutFacts::sized(1, NonZeroU64::new(1).unwrap()),
        JsFacts::plain(T_BOOL),
    ));
    interns.types.insert(mk_int(T_I32, true, IntWidth::W32));

    let mut jf = JsFacts::plain(T_VAL);
    jf.is_indirect = true;
    jf.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    let mut val_desc = desc(
        T_VAL,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 811,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_v0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: T_I32,
                            offset: 4,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_v1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: T_I32,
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
        LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
        jf,
    );
    val_desc.name = Some(s_val);
    interns.types.insert(val_desc);
    interns.types.insert(desc(
        T_REF_VAL,
        TypeKind::Reference {
            pointee: T_VAL,
            mutable: false,
        },
        LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        JsFacts::plain(T_REF_VAL),
    ));
    interns.types.insert(desc(
        T_MUT_VAL,
        TypeKind::Reference {
            pointee: T_VAL,
            mutable: true,
        },
        LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        JsFacts::plain(T_MUT_VAL),
    ));
    interns.types.insert(desc(
        T_MUT_I32,
        TypeKind::Reference {
            pointee: T_I32,
            mutable: true,
        },
        LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        JsFacts::plain(T_MUT_I32),
    ));
    interns.types.insert(desc(
        T_RAW_I32,
        TypeKind::RawPointer {
            pointee: T_I32,
            mutable: true,
        },
        LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        JsFacts::plain(T_RAW_I32),
    ));
    let tbl = interns.types.clone();

    let run_checked = |f: &mut Func| {
        f.verify(&tbl).expect("pre verify");
        let mut witnesses = Vec::new();
        let _ = run_with_interns(f, &tbl, &interns, &Options::default(), &mut witnesses);
        f.verify(&tbl).expect("post verify");
        for w in &witnesses {
            w.check(&tbl).expect("witness must check");
        }
    };

    // 1. Positive A: shared borrow of Freeze enum across CFG block-parameter join folds Discriminant.
    {
        let mut b = FuncBuilder::new(
            mk_item(9971),
            Signature {
                arguments: vec![T_BOOL, T_I32, T_REF_VAL],
                result: T_I32,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let cond = b.param(T_BOOL, NO_ORIGIN);
        let x = b.param(T_I32, NO_ORIGIN);
        let other_ref = b.param(T_REF_VAL, NO_ORIGIN);
        let bb_t = b.block();
        let bb_f = b.block();
        let bb_join = b.block();
        let l_param = b.block_param(bb_join, T_REF_VAL, NO_ORIGIN);
        let arm1 = b.block();
        let arm_dead = b.block();

        let g = b.op(
            e,
            OpKind::Aggregate {
                ty: T_VAL,
                variant: 1,
                active_field: None,
                fields: vec![x],
            },
            T_VAL,
            NO_ORIGIN,
        );
        b.terminate(
            e,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: T_BOOL,
                cases: vec![SwitchCase::bare(1, bb_t)],
                default: BlockTarget::bare(bb_f),
            },
        );
        let r_g = b.op(
            bb_t,
            OpKind::BorrowView {
                root: Root::Value(g),
                path: Vec::new(),
                mutable: false,
            },
            T_REF_VAL,
            NO_ORIGIN,
        );
        b.terminate(bb_t, RTerm::Goto(BlockTarget::new(bb_join, vec![r_g])));
        b.terminate(
            bb_f,
            RTerm::Goto(BlockTarget::new(bb_join, vec![other_ref])),
        );
        b.effect(
            bb_join,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(9995),
                    link_name: s_sink,
                },
                args: vec![l_param],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        let d = b.op(bb_join, OpKind::Discriminant(g), T_U8, NO_ORIGIN);
        b.terminate(
            bb_join,
            RTerm::Switch {
                scrut: d,
                scrut_ty: T_U8,
                cases: vec![SwitchCase::bare(1, arm1)],
                default: BlockTarget::bare(arm_dead),
            },
        );
        let c1 = b.op(arm1, constant(1), T_I32, NO_ORIGIN);
        b.terminate(arm1, RTerm::Return(Some(c1)));
        let c9 = b.op(arm_dead, constant(9), T_I32, NO_ORIGIN);
        b.terminate(arm_dead, RTerm::Return(Some(c9)));

        let mut f = b.finish();
        run_checked(&mut f);
        assert!(
            f.blocks
                .iter()
                .filter(|blk| matches!(blk.term, RTerm::Switch { .. }))
                .count()
                == 1,
            "shared borrow across CFG join must fold trailing Discriminant switch (leaving only cond switch):\n{f:#?}"
        );
        assert!(
            !f.blocks.iter().any(|blk| {
                blk.plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::Const(ConstTree::Scalar { bits: 9, .. })))
            }),
            "folded switch must remove dead arm returning 9:\n{f:#?}"
        );
    }

    // 2. Positive B: mutable borrow of variant payload field (`[Downcast(1), Field(0)]`) on Tag enum
    //    does NOT change discriminant, so trailing Discriminant(m) still folds to 1.
    //    Negative B: casting that payload borrow to a raw pointer MUST fail closed!
    for (hash, cast_raw) in [(9972u64, false), (9973u64, true)] {
        let mut b = FuncBuilder::new(
            mk_item(hash),
            Signature {
                arguments: vec![T_I32],
                result: T_I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let x = b.param(T_I32, NO_ORIGIN);
        let arm1 = b.block();
        let arm_dead = b.block();

        let m = b.op(
            e,
            OpKind::Aggregate {
                ty: T_VAL,
                variant: 1,
                active_field: None,
                fields: vec![x],
            },
            T_VAL,
            NO_ORIGIN,
        );
        let payload_mut = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(m),
                path: vec![
                    Proj::Downcast { variant: 1 },
                    Proj::Field {
                        field: 0,
                        ty: T_I32,
                    },
                ],
                mutable: true,
            },
            T_MUT_I32,
            NO_ORIGIN,
        );
        let arg = if cast_raw {
            b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: payload_mut,
                    from: T_MUT_I32,
                    to: T_RAW_I32,
                },
                T_RAW_I32,
                NO_ORIGIN,
            )
        } else {
            payload_mut
        };
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(9996),
                    link_name: s_sink,
                },
                args: vec![arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        let d = b.op(e, OpKind::Discriminant(m), T_U8, NO_ORIGIN);
        b.terminate(
            e,
            RTerm::Switch {
                scrut: d,
                scrut_ty: T_U8,
                cases: vec![SwitchCase::bare(1, arm1)],
                default: BlockTarget::bare(arm_dead),
            },
        );
        let c1 = b.op(arm1, constant(1), T_I32, NO_ORIGIN);
        b.terminate(arm1, RTerm::Return(Some(c1)));
        let c9 = b.op(arm_dead, constant(9), T_I32, NO_ORIGIN);
        b.terminate(arm_dead, RTerm::Return(Some(c9)));

        let mut f = b.finish();
        run_checked(&mut f);
        let has_switch = f
            .blocks
            .iter()
            .any(|blk| matches!(blk.term, RTerm::Switch { .. }));
        if !cast_raw {
            assert!(
                !has_switch,
                "variant-payload mutable borrow on Tag enum must still fold Discriminant:\n{f:#?}"
            );
        } else {
            assert!(
                has_switch,
                "SOUNDNESS: raw-pointer cast of variant-payload borrow MUST NOT fold Discriminant:\n{f:#?}"
            );
        }
    }

    // 3. Positive C: single-store Freeze Cell preserves discriminant across value load + call.
    //    Negative C1: mutably borrowed Cell MUST fail closed.
    //    Negative C2: multi-store Cell MUST fail closed.
    #[derive(Clone, Copy)]
    enum CellMode {
        SingleStoreClean,
        MutBorrowed,
        TwoStores,
    }
    for (hash, label, mode) in [
        (
            9974u64,
            "single-store clean cell",
            CellMode::SingleStoreClean,
        ),
        (9975u64, "mutably borrowed cell", CellMode::MutBorrowed),
        (9976u64, "two-store cell", CellMode::TwoStores),
    ] {
        let mut b = FuncBuilder::new(
            mk_item(hash),
            Signature {
                arguments: vec![T_BOOL, T_I32],
                result: T_I32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let cond = b.param(T_BOOL, NO_ORIGIN);
        let x = b.param(T_I32, NO_ORIGIN);
        let cell = b.cell(T_VAL, false, NO_ORIGIN);
        let bb_after = b.block();
        let arm1 = b.block();
        let arm_dead = b.block();

        b.effect(e, OpKind::CellAlloc(cell), NO_ORIGIN);
        let agg1 = b.op(
            e,
            OpKind::Aggregate {
                ty: T_VAL,
                variant: 1,
                active_field: None,
                fields: vec![x],
            },
            T_VAL,
            NO_ORIGIN,
        );
        b.effect(e, OpKind::CellStore { cell, v: agg1 }, NO_ORIGIN);
        match mode {
            CellMode::SingleStoreClean => {
                let loaded_arg = b.op(e, OpKind::CellLoad(cell), T_VAL, NO_ORIGIN);
                b.effect(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(9997),
                            link_name: s_sink,
                        },
                        args: vec![loaded_arg],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    NO_ORIGIN,
                );
                b.terminate(e, RTerm::Goto(BlockTarget::bare(bb_after)));
            }
            CellMode::MutBorrowed => {
                let r_mut = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path: Vec::new(),
                        mutable: true,
                    },
                    T_MUT_VAL,
                    NO_ORIGIN,
                );
                b.effect(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(9997),
                            link_name: s_sink,
                        },
                        args: vec![r_mut],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    NO_ORIGIN,
                );
                b.terminate(e, RTerm::Goto(BlockTarget::bare(bb_after)));
            }
            CellMode::TwoStores => {
                let bb_ov = b.block();
                b.terminate(
                    e,
                    RTerm::Switch {
                        scrut: cond,
                        scrut_ty: T_BOOL,
                        cases: vec![SwitchCase::bare(1, bb_ov)],
                        default: BlockTarget::bare(bb_after),
                    },
                );
                let agg0 = b.op(
                    bb_ov,
                    OpKind::Aggregate {
                        ty: T_VAL,
                        variant: 0,
                        active_field: None,
                        fields: vec![x],
                    },
                    T_VAL,
                    NO_ORIGIN,
                );
                b.effect(bb_ov, OpKind::CellStore { cell, v: agg0 }, NO_ORIGIN);
                b.terminate(bb_ov, RTerm::Goto(BlockTarget::bare(bb_after)));
            }
        }
        let loaded_after = b.op(bb_after, OpKind::CellLoad(cell), T_VAL, NO_ORIGIN);
        let d = b.op(
            bb_after,
            OpKind::Discriminant(loaded_after),
            T_U8,
            NO_ORIGIN,
        );
        b.terminate(
            bb_after,
            RTerm::Switch {
                scrut: d,
                scrut_ty: T_U8,
                cases: vec![SwitchCase::bare(1, arm1)],
                default: BlockTarget::bare(arm_dead),
            },
        );
        let c1 = b.op(arm1, constant(1), T_I32, NO_ORIGIN);
        b.terminate(arm1, RTerm::Return(Some(c1)));
        let c9 = b.op(arm_dead, constant(9), T_I32, NO_ORIGIN);
        b.terminate(arm_dead, RTerm::Return(Some(c9)));

        let mut f = b.finish();
        run_checked(&mut f);
        let has_dead9 = f.blocks.iter().any(|blk| {
            blk.plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Const(ConstTree::Scalar { bits: 9, .. })))
        });
        if matches!(mode, CellMode::SingleStoreClean) {
            assert!(
                !has_dead9,
                "{label} must fold Discriminant(CellLoad(cell)) to 1 and eliminate dead arm:\n{f:#?}"
            );
        } else {
            assert!(
                has_dead9,
                "SOUNDNESS: {label} MUST NOT fold Discriminant(CellLoad(cell)):\n{f:#?}"
            );
        }
    }

    // 4. Negative D: mutable borrow across CFG block-parameter join MUST fail closed!
    {
        let mut b = FuncBuilder::new(
            mk_item(9977),
            Signature {
                arguments: vec![T_BOOL, T_I32, T_MUT_VAL],
                result: T_I32,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let cond = b.param(T_BOOL, NO_ORIGIN);
        let x = b.param(T_I32, NO_ORIGIN);
        let other_mut = b.param(T_MUT_VAL, NO_ORIGIN);
        let bb_t = b.block();
        let bb_f = b.block();
        let bb_join = b.block();
        let l_param = b.block_param(bb_join, T_MUT_VAL, NO_ORIGIN);
        let arm1 = b.block();
        let arm_dead = b.block();

        let g = b.op(
            e,
            OpKind::Aggregate {
                ty: T_VAL,
                variant: 1,
                active_field: None,
                fields: vec![x],
            },
            T_VAL,
            NO_ORIGIN,
        );
        b.terminate(
            e,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: T_BOOL,
                cases: vec![SwitchCase::bare(1, bb_t)],
                default: BlockTarget::bare(bb_f),
            },
        );
        let r_g = b.op(
            bb_t,
            OpKind::BorrowView {
                root: Root::Value(g),
                path: Vec::new(),
                mutable: true,
            },
            T_MUT_VAL,
            NO_ORIGIN,
        );
        b.terminate(bb_t, RTerm::Goto(BlockTarget::new(bb_join, vec![r_g])));
        b.terminate(
            bb_f,
            RTerm::Goto(BlockTarget::new(bb_join, vec![other_mut])),
        );
        b.effect(
            bb_join,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(9998),
                    link_name: s_sink,
                },
                args: vec![l_param],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        let d = b.op(bb_join, OpKind::Discriminant(g), T_U8, NO_ORIGIN);
        b.terminate(
            bb_join,
            RTerm::Switch {
                scrut: d,
                scrut_ty: T_U8,
                cases: vec![SwitchCase::bare(1, arm1)],
                default: BlockTarget::bare(arm_dead),
            },
        );
        let c1 = b.op(arm1, constant(1), T_I32, NO_ORIGIN);
        b.terminate(arm1, RTerm::Return(Some(c1)));
        let c9 = b.op(arm_dead, constant(9), T_I32, NO_ORIGIN);
        b.terminate(arm_dead, RTerm::Return(Some(c9)));

        let mut f = b.finish();
        run_checked(&mut f);
        assert!(
            f.blocks.iter().any(|blk| {
                blk.plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::Const(ConstTree::Scalar { bits: 9, .. })))
            }),
            "SOUNDNESS: mutable borrow across CFG join MUST NOT fold Discriminant:\n{f:#?}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "self-contained Option<Hook> NullNiche + Tag fixture testing post-match drop merge threading and fail-closed soundness"
)]
fn wave7b_dominating_discr_threads_post_match_drop_merge_and_folds_inner_tag() {
    use crate::jir::types::{
        FieldDescriptor, FieldKey, SpecializedEnumRepr, VariantDescriptor, WireEnumRepr,
    };
    use std::num::NonZeroU64;

    const T_U8: TypeId = TypeId(20);
    const T_I32: TypeId = TypeId(21);
    const T_HOOK: TypeId = TypeId(22);
    const T_OPT_HOOK: TypeId = TypeId(23);

    let mut interns = crate::jir::interns::Interns::new();
    let s_h0 = interns.intern_str("State");
    let s_h1 = interns.intern_str("Effect");
    let s_h2 = interns.intern_str("Memo");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_hook = interns.intern_str("test::Hook");
    let s_opt = interns.intern_str("test::OptionHook");
    let s_eff_a = interns.intern_str("test::eff_a");
    let s_eff_b = interns.intern_str("test::eff_b");
    let s_drop_memo = interns.intern_str("test::drop_memo");
    let s_drop_other = interns.intern_str("test::drop_other");
    let desc = |id: TypeId, kind: TypeKind, layout: LayoutFacts, js: JsFacts| TypeDescriptor {
        id,
        name: None,
        kind,
        layout,
        js,
    };

    let mk_item = |h: u64| ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: h,
        },
        instantiation: 0,
    };

    let mk_int = |id: TypeId, signed: bool, width: IntWidth| {
        desc(
            id,
            TypeKind::Integer { signed, width },
            LayoutFacts::sized(
                u64::from(width.bytes()),
                NonZeroU64::new(u64::from(width.bytes())).unwrap(),
            ),
            JsFacts {
                shape: JsShape::Int(IntFacts { signed, width }),
                ..JsFacts::plain(id)
            },
        )
    };
    interns.types.insert(mk_int(T_U8, false, IntWidth::W8));
    interns.types.insert(mk_int(T_I32, true, IntWidth::W32));

    // Hook: 3-variant Tag enum (0=State, 1=Effect, 2=Memo).
    let mut jf_hook = JsFacts::plain(T_HOOK);
    jf_hook.is_indirect = true;
    jf_hook.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    let mut hook_desc = desc(
        T_HOOK,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 821,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_h0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: T_I32,
                            offset: 4,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_h1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: T_I32,
                            offset: 4,
                        }]),
                        logical_discr: 1,
                    },
                    VariantDescriptor {
                        name: s_h2,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: T_I32,
                            offset: 4,
                        }]),
                        logical_discr: 2,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
        jf_hook,
    );
    hook_desc.name = Some(s_hook);
    interns.types.insert(hook_desc);

    // Option<Hook>: 2-variant NullNiche enum (0=None, 1=Some(Hook)).
    let mut jf_opt = JsFacts::plain(T_OPT_HOOK);
    jf_opt.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    let mut opt_desc = desc(
        T_OPT_HOOK,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 822,
            },
            args: Vec::new(),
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
                            key: FieldKey::Index(0),
                            ty: T_HOOK,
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
        LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
        jf_opt,
    );
    opt_desc.name = Some(s_opt);
    interns.types.insert(opt_desc);
    let mut tbl = interns.types.clone();
    tbl.set_specialized_enum_repr(
        T_OPT_HOOK,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    let build_post_match_drop = |hash: u64, other_hook_also_merges: bool| {
        let mut b = FuncBuilder::new(
            mk_item(hash),
            Signature {
                arguments: vec![T_OPT_HOOK],
                result: T_I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e_blk = FuncBuilder::ENTRY;
        let opt_val = b.param(T_OPT_HOOK, NO_ORIGIN);
        let bb_none = b.block();
        let bb_some = b.block();
        let bb_memo = b.block();
        let bb_other_hook = b.block();
        let bb_merge = b.block();
        let bb_drop_some = b.block();
        let bb_drop_memo = b.block();
        let bb_drop_other = b.block();
        let bb_after = b.block();

        let d_opt = b.op(e_blk, OpKind::Discriminant(opt_val), T_U8, NO_ORIGIN);
        b.terminate(
            e_blk,
            RTerm::Switch {
                scrut: d_opt,
                scrut_ty: T_U8,
                cases: vec![SwitchCase::bare(0, bb_none), SwitchCase::bare(1, bb_some)],
                default: BlockTarget::bare(bb_none),
            },
        );

        // None arm: calls eff_a(), jumps to bb_merge.
        b.effect(
            bb_none,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(9981),
                    link_name: s_eff_a,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(bb_none, RTerm::Goto(BlockTarget::bare(bb_merge)));

        // Some arm: extracts Hook payload and switches on Hook's discriminant.
        let hook1 = b.op(
            bb_some,
            OpKind::Field {
                base: opt_val,
                variant: Some(1),
                field: 0,
            },
            T_HOOK,
            NO_ORIGIN,
        );
        let d_hook1 = b.op(bb_some, OpKind::Discriminant(hook1), T_U8, NO_ORIGIN);
        b.terminate(
            bb_some,
            RTerm::Switch {
                scrut: d_hook1,
                scrut_ty: T_U8,
                cases: vec![SwitchCase::bare(2, bb_memo)],
                default: BlockTarget::bare(bb_other_hook),
            },
        );

        // Memo arm: calls eff_b(), jumps to bb_merge.
        b.effect(
            bb_memo,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(9982),
                    link_name: s_eff_b,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(bb_memo, RTerm::Goto(BlockTarget::bare(bb_merge)));

        // Other Hook variant arm: either exits early (positive) or also jumps to bb_merge (negative).
        if other_hook_also_merges {
            b.terminate(bb_other_hook, RTerm::Goto(BlockTarget::bare(bb_merge)));
        } else {
            let c99 = b.op(bb_other_hook, constant(99), T_I32, NO_ORIGIN);
            b.terminate(bb_other_hook, RTerm::Return(Some(c99)));
        }

        // Post-match drop merge block: checks Option discriminant again, then Hook discriminant.
        let d_opt_drop = b.op(bb_merge, OpKind::Discriminant(opt_val), T_U8, NO_ORIGIN);
        b.terminate(
            bb_merge,
            RTerm::Switch {
                scrut: d_opt_drop,
                scrut_ty: T_U8,
                cases: vec![
                    SwitchCase::bare(0, bb_after),
                    SwitchCase::bare(1, bb_drop_some),
                ],
                default: BlockTarget::bare(bb_after),
            },
        );

        let hook2 = b.op(
            bb_drop_some,
            OpKind::Field {
                base: opt_val,
                variant: Some(1),
                field: 0,
            },
            T_HOOK,
            NO_ORIGIN,
        );
        let d_hook2 = b.op(bb_drop_some, OpKind::Discriminant(hook2), T_U8, NO_ORIGIN);
        b.terminate(
            bb_drop_some,
            RTerm::Switch {
                scrut: d_hook2,
                scrut_ty: T_U8,
                cases: vec![SwitchCase::bare(2, bb_drop_memo)],
                default: BlockTarget::bare(bb_drop_other),
            },
        );

        b.effect(
            bb_drop_memo,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(9983),
                    link_name: s_drop_memo,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(bb_drop_memo, RTerm::Goto(BlockTarget::bare(bb_after)));

        b.effect(
            bb_drop_other,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(9984),
                    link_name: s_drop_other,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(bb_drop_other, RTerm::Goto(BlockTarget::bare(bb_after)));

        let c0 = b.op(bb_after, constant(0), T_I32, NO_ORIGIN);
        b.terminate(bb_after, RTerm::Return(Some(c0)));
        b.finish()
    };

    let calls_link_name = |f: &Func, name: StrId| {
        f.blocks.iter().any(|blk| {
            blk.plain_ops.iter().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } if link_name == name
                )
            })
        })
    };

    // 1. Positive: only None and Some(Memo) reach bb_merge -> bb_merge threads and inner drop switch folds!
    let mut f_pos = build_post_match_drop(9988, false);
    f_pos.verify(&tbl).expect("pre pos verify");
    let mut witnesses = Vec::new();
    assert!(run_with_interns(
        &mut f_pos,
        &tbl,
        &interns,
        &Options::default(),
        &mut witnesses
    ));
    f_pos.verify(&tbl).expect("post pos verify");
    for w in &witnesses {
        w.check(&tbl).expect("all witnesses must verify");
    }
    assert!(
        !calls_link_name(&f_pos, s_drop_other),
        "dead drop_other arm must be completely eliminated after threading + dominating inner tag fold:\n{f_pos:#?}"
    );
    assert!(
        calls_link_name(&f_pos, s_eff_a)
            && calls_link_name(&f_pos, s_eff_b)
            && calls_link_name(&f_pos, s_drop_memo),
        "live paths eff_a, eff_b, and drop_memo must be preserved:\n{f_pos:#?}"
    );
    assert_eq!(
        f_pos
            .blocks
            .iter()
            .filter(|blk| matches!(blk.term, RTerm::Switch { .. }))
            .count(),
        2,
        "only the 2 original entry switches (Option + Hook) should remain; both drop switches must vanish:\n{f_pos:#?}"
    );

    // 2. Negative: when non-Memo Hook variants also reach bb_merge, drop_other MUST remain reachable!
    let mut f_neg = build_post_match_drop(9989, true);
    f_neg.verify(&tbl).expect("pre neg verify");
    let mut w_neg = Vec::new();
    let _ = run_with_interns(&mut f_neg, &tbl, &interns, &Options::default(), &mut w_neg);
    f_neg.verify(&tbl).expect("post neg verify");
    for w in &w_neg {
        w.check(&tbl).expect("neg witnesses must verify");
    }
    assert!(
        calls_link_name(&f_neg, s_drop_other),
        "SOUNDNESS: drop_other MUST remain reachable when non-Memo Hook variants reach bb_merge:\n{f_neg:#?}"
    );
}

#[test]
fn fold_dominating_switch_values_folds_finite_domain_default_and_skips_cfg_on_distinct_scruts() {
    let tbl = table();
    let mk_sig = |args: Vec<TypeId>| Signature {
        arguments: args.clone(),
        result: I32,
        abi: AbiSignature {
            parameters: args.len() as u16,
            spread: None,
            caller_location: false,
            inline: InlineHint::None,
        },
    };
    let mk_item = |hash: u64| ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: hash,
        },
        instantiation: 0,
    };

    // 1. Multi-switch with block-parameter finite domain `{0, 1, 2}`:
    //    `outer` switches on `tag` for `1 | 2`; its `default` arm implies `tag == 0` and loops
    //    into `inner` which re-switches on `Copy(tag)`. `inner` must fold to `Goto(b_zero)`.
    let mut b = FuncBuilder::new(mk_item(12_001), mk_sig(vec![I32]));
    let entry = FuncBuilder::ENTRY;
    let cond = b.param(I32, NO_ORIGIN);
    let b_s0 = b.block();
    let b_s1 = b.block();
    let b_s2 = b.block();
    let b_merge = b.block();
    let tag_param = b.block_param(b_merge, I32, NO_ORIGIN);
    let b_arm1 = b.block();
    let b_arm2 = b.block();
    let b_def = b.block();
    let b_zero = b.block();
    let b_dead = b.block();

    b.terminate(
        entry,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(1, b_s1), SwitchCase::bare(2, b_s2)],
            default: BlockTarget::bare(b_s0),
        },
    );
    let c0 = b.op(b_s0, constant(0), I32, NO_ORIGIN);
    b.terminate(b_s0, RTerm::Goto(BlockTarget::new(b_merge, vec![c0])));
    let c1 = b.op(b_s1, constant(1), I32, NO_ORIGIN);
    b.terminate(b_s1, RTerm::Goto(BlockTarget::new(b_merge, vec![c1])));
    let c2 = b.op(b_s2, constant(2), I32, NO_ORIGIN);
    b.terminate(b_s2, RTerm::Goto(BlockTarget::new(b_merge, vec![c2])));

    // Outer switch on `tag_param` with `1 => b_arm1, 2 => b_arm2, default => b_def`.
    b.terminate(
        b_merge,
        RTerm::Switch {
            scrut: tag_param,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(1, b_arm1), SwitchCase::bare(2, b_arm2)],
            default: BlockTarget::bare(b_def),
        },
    );
    let r1 = b.op(b_arm1, constant(10), I32, NO_ORIGIN);
    b.terminate(b_arm1, RTerm::Return(Some(r1)));
    let r2 = b.op(b_arm2, constant(20), I32, NO_ORIGIN);
    b.terminate(b_arm2, RTerm::Return(Some(r2)));

    // Inner switch inside `default` arm on `Copy(tag_param)`: domain `{0, 1, 2} \ {1, 2} = {0}`.
    let tag_copy = b.op(b_def, OpKind::Copy(tag_param), I32, NO_ORIGIN);
    b.terminate(
        b_def,
        RTerm::Switch {
            scrut: tag_copy,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, b_zero), SwitchCase::bare(1, b_dead)],
            default: BlockTarget::bare(b_dead),
        },
    );
    let r0 = b.op(b_zero, constant(30), I32, NO_ORIGIN);
    b.terminate(b_zero, RTerm::Return(Some(r0)));
    let r99 = b.op(b_dead, constant(99), I32, NO_ORIGIN);
    b.terminate(b_dead, RTerm::Return(Some(r99)));

    let mut f_dom = b.finish();
    f_dom.verify(&tbl).expect("pre-fold verifies");
    let mut cfg = CfgCache::new();
    let mut scratch = DceScratch::default();
    let (changed, _) = FuncMut::track(&mut f_dom, |fm| {
        const_fold::fold_dominating_switch_values(fm, &tbl, &mut cfg, &mut scratch)
    });
    assert!(changed, "finite-domain default arm switch must fold");
    f_dom.verify(&tbl).expect("post-fold verifies");
    assert!(
        matches!(&f_dom.blocks[b_def].term, RTerm::Goto(t) if t.block == b_zero),
        "inner switch on default arm must fold to Goto(b_zero), got {:?}",
        f_dom.blocks[b_def].term
    );

    // 2. Single-switch function must return false WITHOUT constructing `Cfg`.
    let mut b_single = FuncBuilder::new(mk_item(12_002), mk_sig(vec![I32]));
    let s_entry = FuncBuilder::ENTRY;
    let sx = b_single.param(I32, NO_ORIGIN);
    let s_a = b_single.block();
    let s_b = b_single.block();
    b_single.terminate(
        s_entry,
        RTerm::Switch {
            scrut: sx,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, s_a)],
            default: BlockTarget::bare(s_b),
        },
    );
    let sa = b_single.op(s_a, constant(1), I32, NO_ORIGIN);
    b_single.terminate(s_a, RTerm::Return(Some(sa)));
    let sb = b_single.op(s_b, constant(2), I32, NO_ORIGIN);
    b_single.terminate(s_b, RTerm::Return(Some(sb)));
    let mut f_single = b_single.finish();
    let mut cfg_single = CfgCache::new();
    let (ch_single, _) = FuncMut::track(&mut f_single, |fm| {
        const_fold::fold_dominating_switch_values(fm, &tbl, &mut cfg_single, &mut scratch)
    });
    assert!(!ch_single);
    assert!(
        cfg_single.get_cached().is_none(),
        "single-switch function must not build Cfg"
    );

    // 3. Multi-switch function with distinct scrutinees must return false WITHOUT constructing `Cfg`.
    let mut b_dist = FuncBuilder::new(mk_item(12_003), mk_sig(vec![I32, I32]));
    let d_entry = FuncBuilder::ENTRY;
    let dx = b_dist.param(I32, NO_ORIGIN);
    let dy = b_dist.param(I32, NO_ORIGIN);
    let d_mid = b_dist.block();
    let d_r1 = b_dist.block();
    let d_r2 = b_dist.block();
    let d_r3 = b_dist.block();
    b_dist.terminate(
        d_entry,
        RTerm::Switch {
            scrut: dx,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, d_mid)],
            default: BlockTarget::bare(d_r1),
        },
    );
    b_dist.terminate(
        d_mid,
        RTerm::Switch {
            scrut: dy,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, d_r2)],
            default: BlockTarget::bare(d_r3),
        },
    );
    let dv1 = b_dist.op(d_r1, constant(1), I32, NO_ORIGIN);
    b_dist.terminate(d_r1, RTerm::Return(Some(dv1)));
    let dv2 = b_dist.op(d_r2, constant(2), I32, NO_ORIGIN);
    b_dist.terminate(d_r2, RTerm::Return(Some(dv2)));
    let dv3 = b_dist.op(d_r3, constant(3), I32, NO_ORIGIN);
    b_dist.terminate(d_r3, RTerm::Return(Some(dv3)));
    let mut f_dist = b_dist.finish();
    let mut cfg_dist = CfgCache::new();
    let (ch_dist, _) = FuncMut::track(&mut f_dist, |fm| {
        const_fold::fold_dominating_switch_values(fm, &tbl, &mut cfg_dist, &mut scratch)
    });
    assert!(!ch_dist);
    assert!(
        cfg_dist.get_cached().is_none(),
        "distinct-scrutinee multi-switch function must not build Cfg"
    );
}

#[test]
fn fold_dominating_discriminants_hoists_alias_across_multi_arms_and_skips_cfg_when_ineligible() {
    use crate::jir::types::{
        EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, PointerForm, VariantDescriptor,
        WireEnumRepr,
    };

    const U32_T: TypeId = TypeId(100);
    const DISCR_I32: TypeId = TypeId(101);
    const ENUM3: TypeId = TypeId(102);
    const REF_U32: TypeId = TypeId(103);

    let mut tbl = TypeTable::new();
    let mut u32_js = JsFacts::plain(U32_T);
    u32_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    tbl.insert(TypeDescriptor {
        id: U32_T,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: u32_js,
    });
    let mut discr_js = JsFacts::plain(DISCR_I32);
    discr_js.shape = JsShape::Int(IntFacts {
        signed: true,
        width: IntWidth::W32,
    });
    tbl.insert(TypeDescriptor {
        id: DISCR_I32,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: discr_js,
    });
    let mut enum_js = JsFacts::plain(ENUM3);
    enum_js.is_indirect = true;
    enum_js.needs_clone = true;
    enum_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    tbl.insert(TypeDescriptor {
        id: ENUM3,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 12_100,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: StrId(0),
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32_T,
                            offset: 4,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: StrId(1),
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32_T,
                            offset: 4,
                        }]),
                        logical_discr: 1,
                    },
                    VariantDescriptor {
                        name: StrId(2),
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32_T,
                            offset: 4,
                        }]),
                        logical_discr: 2,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: enum_js,
    });
    let mut ref_u32_js = JsFacts::plain(REF_U32);
    ref_u32_js.shape = JsShape::Pointer(PointerForm::Slot);
    tbl.insert(TypeDescriptor {
        id: REF_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32_T,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: ref_u32_js,
    });

    // 1. 3-variant enum switch with inner loop-invariant discriminant reloads across ALL 3 arms
    //    (explicit arms 0, 1 and unique-remaining default arm 2), each mutating only its own
    //    variant payload. Hoisted alias/clobber analysis must fold all 3 inner discriminants!
    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 12_101,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![ENUM3],
            result: DISCR_I32,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        },
    );
    let entry = FuncBuilder::ENTRY;
    let e_val = b.param(ENUM3, NO_ORIGIN);
    let d0 = b.op(entry, OpKind::Discriminant(e_val), DISCR_I32, NO_ORIGIN);
    let mut arm_blocks = Vec::new();
    let mut inner_discrs = Vec::new();
    for variant in 0u32..3 {
        let arm = b.block();
        let loop_hdr = b.block();
        let exit = b.block();
        b.terminate(arm, RTerm::Goto(BlockTarget::bare(loop_hdr)));
        let sub = b.op(
            loop_hdr,
            OpKind::BorrowView {
                root: Root::Value(e_val),
                path: vec![
                    Proj::Downcast { variant },
                    Proj::Field {
                        field: 0,
                        ty: U32_T,
                    },
                ],
                mutable: true,
            },
            REF_U32,
            NO_ORIGIN,
        );
        let cv = b.op(
            loop_hdr,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(variant + 10),
                width: IntWidth::W32,
            }),
            U32_T,
            NO_ORIGIN,
        );
        b.effect(
            loop_hdr,
            OpKind::StoreThrough { ptr: sub, v: cv },
            NO_ORIGIN,
        );
        let d_inner = b.op(loop_hdr, OpKind::Discriminant(e_val), DISCR_I32, NO_ORIGIN);
        b.terminate(
            loop_hdr,
            RTerm::Switch {
                scrut: d_inner,
                scrut_ty: DISCR_I32,
                cases: vec![SwitchCase::bare(u128::from(variant), exit)],
                default: BlockTarget::bare(loop_hdr),
            },
        );
        b.terminate(exit, RTerm::Return(Some(d_inner)));
        arm_blocks.push((arm, loop_hdr));
        inner_discrs.push(d_inner);
    }
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: d0,
            scrut_ty: DISCR_I32,
            cases: vec![
                SwitchCase::bare(0, arm_blocks[0].0),
                SwitchCase::bare(1, arm_blocks[1].0),
            ],
            default: BlockTarget::bare(arm_blocks[2].0),
        },
    );

    let mut func = b.finish();
    func.verify(&tbl).expect("pre-fold verifies");
    let mut cfg = CfgCache::new();
    let mut scratch = DceScratch::default();
    let (changed, _) = FuncMut::track(&mut func, |fm| {
        const_fold::fold_dominating_discriminants(fm, &tbl, None, &mut cfg, &mut scratch)
    });
    assert!(changed, "all 3 arm loop discriminants must fold");
    func.verify(&tbl).expect("post-fold verifies");
    for (variant, &(_, loop_hdr)) in arm_blocks.iter().enumerate() {
        let d_inner = inner_discrs[variant];
        let op = func.blocks[loop_hdr]
            .plain_ops
            .iter()
            .find(|op| op.result == Some(d_inner))
            .expect("folded discriminant op");
        assert!(
            matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar {
                    bits,
                    width: IntWidth::W32
                }) if bits == variant as u128
            ),
            "arm {variant} inner discriminant must fold to {variant}, got {:?}",
            op.kind
        );
    }

    // 2. Single-discriminant function must return false WITHOUT building `Cfg`.
    let mut b_one = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 12_102,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![ENUM3],
            result: DISCR_I32,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        },
    );
    let e_one = b_one.param(ENUM3, NO_ORIGIN);
    let d_one = b_one.op(
        FuncBuilder::ENTRY,
        OpKind::Discriminant(e_one),
        DISCR_I32,
        NO_ORIGIN,
    );
    let b_t = b_one.block();
    let b_f = b_one.block();
    b_one.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: d_one,
            scrut_ty: DISCR_I32,
            cases: vec![SwitchCase::bare(0, b_t)],
            default: BlockTarget::bare(b_f),
        },
    );
    b_one.terminate(b_t, RTerm::Return(Some(d_one)));
    b_one.terminate(b_f, RTerm::Return(Some(d_one)));
    let mut f_one = b_one.finish();
    let mut cfg_one = CfgCache::new();
    let (ch_one, _) = FuncMut::track(&mut f_one, |fm| {
        const_fold::fold_dominating_discriminants(fm, &tbl, None, &mut cfg_one, &mut scratch)
    });
    assert!(!ch_one);
    assert!(
        cfg_one.get_cached().is_none(),
        "single-discriminant function must not build Cfg"
    );
}

#[test]
fn collapse_identical_switches_folds_forwarders_and_arms_and_skips_cfg_on_plain_if_else() {
    let tbl = table();
    let mk_sig = Signature {
        arguments: vec![I32],
        result: I32,
        abi: AbiSignature {
            parameters: 1,
            spread: None,
            caller_location: false,
            inline: InlineHint::None,
        },
    };
    let mk_item = |hash: u64| ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: hash,
        },
        instantiation: 0,
    };

    // 1. Multi-arm switch with empty-Goto forwarders leading into alpha-equivalent bodies:
    //    `bypass_switch_empty_forwarders` + `merge_identical_switch_arms` + `prune_redundant`
    //    must collapse the entire switch to `Goto`!
    let mut b = FuncBuilder::new(mk_item(12_201), mk_sig.clone());
    let entry = FuncBuilder::ENTRY;
    let x = b.param(I32, NO_ORIGIN);
    let fwd0 = b.block();
    let fwd1 = b.block();
    let body0 = b.block();
    let body1 = b.block();
    let body_def = b.block();
    b.terminate(fwd0, RTerm::Goto(BlockTarget::bare(body0)));
    b.terminate(fwd1, RTerm::Goto(BlockTarget::bare(body1)));
    for body in [body0, body1, body_def] {
        let k = b.op(body, constant(42), I32, NO_ORIGIN);
        let sum = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: x,
                r: k,
                ty: I32,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(body, RTerm::Return(Some(sum)));
    }
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: x,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, fwd0), SwitchCase::bare(1, fwd1)],
            default: BlockTarget::bare(body_def),
        },
    );
    let mut f_multi = b.finish();
    f_multi.verify(&tbl).expect("pre-collapse verifies");
    let mut cfg = CfgCache::new();
    let mut scratch = DceScratch::default();
    let (mut_res, _) = FuncMut::track(&mut f_multi, |fm| {
        switch_collapse::collapse_identical_switches(fm, &tbl, None, false, &mut cfg, &mut scratch)
    });
    assert_eq!(mut_res, CfgMutation::CfgChanged);
    f_multi.verify(&tbl).expect("post-collapse verifies");
    assert!(
        matches!(f_multi.blocks[entry].term, RTerm::Goto(_)),
        "multi-arm switch with forwarded identical arms must collapse to Goto, got {:?}",
        f_multi.blocks[entry].term
    );

    // 2. Plain 1-case non-atomic `if/else` switch with empty forwarders and identical bodies:
    //    `collapse_identical_switches` (with `interns = None`) must skip `Cfg` construction.
    let mut b_if = FuncBuilder::new(mk_item(12_202), mk_sig);
    let if_entry = FuncBuilder::ENTRY;
    let ix = b_if.param(I32, NO_ORIGIN);
    let if_fwd = b_if.block();
    let if_t = b_if.block();
    let if_f = b_if.block();
    b_if.terminate(if_fwd, RTerm::Goto(BlockTarget::bare(if_t)));
    let kt = b_if.op(if_t, constant(7), I32, NO_ORIGIN);
    b_if.terminate(if_t, RTerm::Return(Some(kt)));
    let kf = b_if.op(if_f, constant(7), I32, NO_ORIGIN);
    b_if.terminate(if_f, RTerm::Return(Some(kf)));
    b_if.terminate(
        if_entry,
        RTerm::Switch {
            scrut: ix,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(1, if_fwd)],
            default: BlockTarget::bare(if_f),
        },
    );
    let mut f_if = b_if.finish();
    f_if.verify(&tbl).expect("pre-if verifies");
    let mut cfg_if = CfgCache::new();
    let (mut_if, _) = FuncMut::track(&mut f_if, |fm| {
        switch_collapse::collapse_identical_switches(
            fm,
            &tbl,
            None,
            false,
            &mut cfg_if,
            &mut scratch,
        )
    });
    assert_eq!(mut_if, CfgMutation::Unchanged);
    assert!(
        cfg_if.get_cached().is_none(),
        "plain 1-case non-atomic switch must not build Cfg"
    );

    // 3. 2-arm (`cases.len() == 1`) atomic switch with an empty forwarder and equivalent
    //    `atomic_load_relaxed` / `atomic_load_acquire` arms: with `interns = Some`, must bypass
    //    the forwarder, merge the identical atomic arms, and collapse to `Goto`!
    let mut interns = Interns::default();
    let ptr_i32 = TypeId(10);
    let mut i32_js = JsFacts::plain(I32);
    i32_js.shape = JsShape::Int(IntFacts {
        signed: true,
        width: IntWidth::W32,
    });
    interns.types.insert(TypeDescriptor {
        id: I32,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: i32_js,
    });
    interns.types.insert(TypeDescriptor {
        id: ptr_i32,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: I32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(ptr_i32),
    });
    let s_relaxed = interns.intern_str("atomic_load_relaxed");
    let s_acquire = interns.intern_str("atomic_load_acquire");
    let mut b_at = FuncBuilder::new(
        mk_item(12_203),
        Signature {
            arguments: vec![I32, ptr_i32],
            result: I32,
            abi: AbiSignature {
                parameters: 2,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        },
    );
    let at_entry = FuncBuilder::ENTRY;
    let at_flag = b_at.param(I32, NO_ORIGIN);
    let at_ptr = b_at.param(ptr_i32, NO_ORIGIN);
    let at_fwd = b_at.block();
    let at_rel = b_at.block();
    let at_acq = b_at.block();
    b_at.terminate(at_fwd, RTerm::Goto(BlockTarget::bare(at_rel)));
    let v_rel = b_at.op(
        at_rel,
        OpKind::Intrinsic {
            name: s_relaxed,
            types: vec![I32],
            args: vec![at_ptr],
            fallback: None,
            track_caller: CallerLocation::None,
        },
        I32,
        NO_ORIGIN,
    );
    b_at.terminate(at_rel, RTerm::Return(Some(v_rel)));
    let v_acq = b_at.op(
        at_acq,
        OpKind::Intrinsic {
            name: s_acquire,
            types: vec![I32],
            args: vec![at_ptr],
            fallback: None,
            track_caller: CallerLocation::None,
        },
        I32,
        NO_ORIGIN,
    );
    b_at.terminate(at_acq, RTerm::Return(Some(v_acq)));
    b_at.terminate(
        at_entry,
        RTerm::Switch {
            scrut: at_flag,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(1, at_fwd)],
            default: BlockTarget::bare(at_acq),
        },
    );
    let mut f_at = b_at.finish();
    f_at.verify(&interns.types).expect("pre-atomic verifies");
    let mut cfg_at = CfgCache::new();
    let (mut_at, _) = FuncMut::track(&mut f_at, |fm| {
        switch_collapse::collapse_identical_switches(
            fm,
            &interns.types,
            Some(&interns),
            false,
            &mut cfg_at,
            &mut scratch,
        )
    });
    assert_eq!(mut_at, CfgMutation::CfgChanged);
    f_at.verify(&interns.types).expect("post-atomic verifies");
    assert!(
        matches!(f_at.blocks[at_entry].term, RTerm::Goto(_)),
        "2-arm atomic switch with forwarded identical arms must collapse to Goto, got {:?}",
        f_at.blocks[at_entry].term
    );
}

#[test]
fn wave1b_copy_elide_no_spurious_dirty_and_switch_discr_prechecks() {
    use mires_object::jir::types::{
        AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts,
        JsShape, LayoutFacts, NominalAbi, PointerForm, StructMeta, TypeDescriptor,
        VariantDescriptor, WireEnumRepr,
    };

    let mk_item = |local_hash: u64| ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash,
        },
        instantiation: 0,
    };

    const U8: TypeId = TypeId(1);
    const PAIR: TypeId = TypeId(2);
    const MUT_REF_PAIR: TypeId = TypeId(3);
    const ENUM_A: TypeId = TypeId(4);
    const ENUM_B: TypeId = TypeId(5);
    const REF_ENUM_A: TypeId = TypeId(6);

    let mut table = TypeTable::new();
    let mut u8_js = JsFacts::plain(U8);
    u8_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W8,
    });
    table.insert(TypeDescriptor {
        id: U8,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: u8_js,
    });
    let mut pair_js = JsFacts::plain(PAIR);
    pair_js.needs_clone = true;
    table.insert(TypeDescriptor {
        id: PAIR,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 12_301,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U8,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: U8,
                        offset: 1,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(2, std::num::NonZeroU64::new(1).unwrap()),
        js: pair_js,
    });
    let mut mut_ref_js = JsFacts::plain(MUT_REF_PAIR);
    mut_ref_js.shape = JsShape::Pointer(PointerForm::Thin);
    table.insert(TypeDescriptor {
        id: MUT_REF_PAIR,
        name: None,
        kind: TypeKind::Reference {
            pointee: PAIR,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: mut_ref_js,
    });
    for (enum_id, hash) in [(ENUM_A, 12_302), (ENUM_B, 12_303)] {
        let mut e_js = JsFacts::plain(enum_id);
        e_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        table.insert(TypeDescriptor {
            id: enum_id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: StrId(0),
                            logical_discr: 0,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: U8,
                                offset: 1,
                            }]),
                        },
                        VariantDescriptor {
                            name: StrId(0),
                            logical_discr: 1,
                            fields: IndexVec::new(),
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(2, std::num::NonZeroU64::new(1).unwrap()),
            js: e_js,
        });
    }
    let mut ref_a_js = JsFacts::plain(REF_ENUM_A);
    ref_a_js.shape = JsShape::Pointer(PointerForm::Thin);
    table.insert(TypeDescriptor {
        id: REF_ENUM_A,
        name: None,
        kind: TypeKind::Reference {
            pointee: ENUM_A,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: ref_a_js,
    });

    // 1. Spurious `FuncMut::raw_mut()` regression: `c = Copy(src)` followed by an intervening
    //    `StoreThrough` barrier before a read-only `Field(c, 0)` enters `elide_redundant_copies_with`
    //    (passing its pre-filter) and returns `false` — `FuncMut` MUST stay strictly clean!
    {
        let mut b = FuncBuilder::new(
            mk_item(12_310),
            Signature {
                arguments: vec![PAIR, MUT_REF_PAIR],
                result: PAIR,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let src = b.param(PAIR, NO_ORIGIN);
        let mptr = b.param(MUT_REF_PAIR, NO_ORIGIN);
        let copy = b.op(entry, OpKind::Copy(src), PAIR, NO_ORIGIN);
        b.effect(entry, OpKind::StoreThrough { ptr: mptr, v: src }, NO_ORIGIN);
        b.terminate(entry, RTerm::Return(Some(copy)));
        let mut func = b.finish();
        func.verify(&table).expect("pre verify");
        let mut cfg = CfgCache::new();
        let mut scratch = DceScratch::default();
        let mut fresh = super::super::copy_elide::FreshOwnedTypeCache::default();
        let (changed, dirty) = FuncMut::track(&mut func, |fm| {
            copy_elide::elide_redundant_copies_with(
                fm,
                &table,
                None,
                &mut cfg,
                &mut scratch,
                &mut fresh,
            )
        });
        assert!(
            !changed,
            "escaping Copy of param after barrier cannot elide"
        );
        assert!(
            !dirty,
            "no-op elide_redundant_copies_with must not spuriously mark FuncMut dirty"
        );
    }

    // 2. `BlockBucket` pre-filter in `merge_identical_switch_arms`:
    //    (a) 3-arm switch whose arms have distinct `BlockBucket`s skips building `Cfg` completely.
    {
        let mut b = FuncBuilder::new(
            mk_item(12_311),
            Signature {
                arguments: vec![U8],
                result: U8,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let x = b.param(U8, NO_ORIGIN);
        let b1 = b.block();
        let b2 = b.block();
        let b3 = b.block();
        // Distinct op counts / terminators => distinct `BlockBucket`s, with no trivial Goto
        // forwarding target so `collapse_identical_switches` stays a strict no-op.
        let c1 = b.op(
            b1,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            U8,
            NO_ORIGIN,
        );
        b.terminate(b1, RTerm::Return(Some(c1)));
        b.terminate(b2, RTerm::Return(Some(x)));
        b.terminate(b3, RTerm::Unreachable);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: x,
                scrut_ty: U8,
                cases: vec![SwitchCase::bare(0, b1), SwitchCase::bare(1, b2)],
                default: BlockTarget::bare(b3),
            },
        );
        let mut func = b.finish();
        func.verify(&table).expect("pre verify");
        let mut cfg = CfgCache::new();
        let mut scratch = DceScratch::default();
        let (mut_res, dirty) = FuncMut::track(&mut func, |fm| {
            switch_collapse::collapse_identical_switches(
                fm,
                &table,
                None,
                false,
                &mut cfg,
                &mut scratch,
            )
        });
        assert!(!mut_res.changed() && !dirty);
        assert!(
            cfg.get_cached().is_none(),
            "distinct BlockBuckets across switch arms must skip building Cfg"
        );
    }

    //    (b) 3-arm switch where 2 arms share identical bucket + ops merges deterministically.
    {
        let mut b = FuncBuilder::new(
            mk_item(12_312),
            Signature {
                arguments: vec![U8],
                result: U8,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let x = b.param(U8, NO_ORIGIN);
        let b1 = b.block();
        let b2 = b.block();
        let b3 = b.block();
        let c1 = b.op(
            b1,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W8,
            }),
            U8,
            NO_ORIGIN,
        );
        b.terminate(b1, RTerm::Return(Some(c1)));
        let c2 = b.op(
            b2,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W8,
            }),
            U8,
            NO_ORIGIN,
        );
        b.terminate(b2, RTerm::Return(Some(c2)));
        b.terminate(b3, RTerm::Return(Some(x)));
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: x,
                scrut_ty: U8,
                cases: vec![SwitchCase::bare(0, b1), SwitchCase::bare(1, b2)],
                default: BlockTarget::bare(b3),
            },
        );
        let mut func = b.finish();
        func.verify(&table).expect("pre verify");
        let mut cfg = CfgCache::new();
        let mut scratch = DceScratch::default();
        let (mut_res, dirty) = FuncMut::track(&mut func, |fm| {
            switch_collapse::collapse_identical_switches(
                fm,
                &table,
                None,
                false,
                &mut cfg,
                &mut scratch,
            )
        });
        assert_eq!(mut_res, CfgMutation::CfgChanged);
        assert!(dirty);
        func.verify(&table).expect("post verify");
        let RTerm::Switch { cases, default, .. } = &func.blocks[entry].term else {
            panic!("expected switch");
        };
        assert_eq!(cases[0].target.block, cases[1].target.block);
        assert_eq!(default.block, b3);
    }

    // 3. `fold_dominating_discriminants` O(switches) pre-check:
    //    (a) Switch on a non-Discriminant param in a function with 2 Discriminant ops skips `Cfg`.
    {
        let mut b = FuncBuilder::new(
            mk_item(12_313),
            Signature {
                arguments: vec![U8, ENUM_A, ENUM_B],
                result: U8,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let flag = b.param(U8, NO_ORIGIN);
        let ea = b.param(ENUM_A, NO_ORIGIN);
        let eb = b.param(ENUM_B, NO_ORIGIN);
        let arm1 = b.block();
        let arm2 = b.block();
        let _d1 = b.op(entry, OpKind::Discriminant(ea), U8, NO_ORIGIN);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: flag,
                scrut_ty: U8,
                cases: vec![SwitchCase::bare(0, arm1)],
                default: BlockTarget::bare(arm2),
            },
        );
        let d2 = b.op(arm1, OpKind::Discriminant(eb), U8, NO_ORIGIN);
        b.terminate(arm1, RTerm::Return(Some(d2)));
        b.terminate(arm2, RTerm::Return(Some(flag)));
        let mut func = b.finish();
        func.verify(&table).expect("pre verify");
        let mut cfg = CfgCache::new();
        let mut scratch = DceScratch::default();
        let (changed, dirty) = FuncMut::track(&mut func, |fm| {
            const_fold::fold_dominating_discriminants(fm, &table, None, &mut cfg, &mut scratch)
        });
        assert!(!changed && !dirty);
        assert!(
            cfg.get_cached().is_none(),
            "switch whose scrutinee is not a Discriminant must skip building Cfg"
        );
    }

    //    (b) Switch on `Discriminant(ENUM_A)` with only `Discriminant(ENUM_B)` in another block
    //        skips building `Cfg`.
    {
        let mut b = FuncBuilder::new(
            mk_item(12_314),
            Signature {
                arguments: vec![ENUM_A, ENUM_B],
                result: U8,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let ea = b.param(ENUM_A, NO_ORIGIN);
        let eb = b.param(ENUM_B, NO_ORIGIN);
        let arm1 = b.block();
        let arm2 = b.block();
        let d1 = b.op(entry, OpKind::Discriminant(ea), U8, NO_ORIGIN);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: d1,
                scrut_ty: U8,
                cases: vec![SwitchCase::bare(0, arm1)],
                default: BlockTarget::bare(arm2),
            },
        );
        let d2 = b.op(arm1, OpKind::Discriminant(eb), U8, NO_ORIGIN);
        b.terminate(arm1, RTerm::Return(Some(d2)));
        b.terminate(arm2, RTerm::Return(Some(d1)));
        let mut func = b.finish();
        func.verify(&table).expect("pre verify");
        let mut cfg = CfgCache::new();
        let mut scratch = DceScratch::default();
        let (changed, dirty) = FuncMut::track(&mut func, |fm| {
            const_fold::fold_dominating_discriminants(fm, &table, None, &mut cfg, &mut scratch)
        });
        assert!(!changed && !dirty);
        assert!(
            cfg.get_cached().is_none(),
            "mismatched enum Discriminant types must skip building Cfg"
        );
    }

    //    (c) Positive: outer switch on `Copy(Discriminant(*ref_a))` folds dominated inner
    //        `Discriminant(*ref_a)` to constant `0`.
    {
        let mut b = FuncBuilder::new(
            mk_item(12_315),
            Signature {
                arguments: vec![REF_ENUM_A],
                result: U8,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let ref_a = b.param(REF_ENUM_A, NO_ORIGIN);
        let arm0 = b.block();
        let arm1 = b.block();
        let load0 = b.op(entry, OpKind::Deref(ref_a), ENUM_A, NO_ORIGIN);
        let d0 = b.op(entry, OpKind::Discriminant(load0), U8, NO_ORIGIN);
        let d0_copy = b.op(entry, OpKind::Copy(d0), U8, NO_ORIGIN);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: d0_copy,
                scrut_ty: U8,
                cases: vec![SwitchCase::bare(0, arm0)],
                default: BlockTarget::bare(arm1),
            },
        );
        let load1 = b.op(arm0, OpKind::Deref(ref_a), ENUM_A, NO_ORIGIN);
        let d1 = b.op(arm0, OpKind::Discriminant(load1), U8, NO_ORIGIN);
        b.terminate(arm0, RTerm::Return(Some(d1)));
        b.terminate(arm1, RTerm::Return(Some(d0)));
        let mut func = b.finish();
        func.verify(&table).expect("pre verify");
        let mut cfg = CfgCache::new();
        let mut scratch = DceScratch::default();
        let (changed, dirty) = FuncMut::track(&mut func, |fm| {
            const_fold::fold_dominating_discriminants(fm, &table, None, &mut cfg, &mut scratch)
        });
        assert!(changed && dirty);
        func.verify(&table).expect("post verify");
        assert!(
            matches!(
                func.blocks[arm0].plain_ops[1].kind,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8
                })
            ),
            "dominated inner Discriminant must fold to Const(0), got {:?}",
            func.blocks[arm0].plain_ops[1].kind
        );
    }
}
