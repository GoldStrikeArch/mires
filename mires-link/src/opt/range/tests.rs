use super::super::witness::BoundsFact;
use super::iv::bitand_transfer;
use super::*;
use crate::analysis::arena::ArenaFieldKind;
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{BlockTarget, FuncBuilder, RCallee, SwitchCase};
use crate::jir::repr::{Proj, Root};
use crate::jir::semantic::StandardOperation;
use crate::jir::semantic::{
    AbiSignature, CallSemantic, DefinitionId, InlineHint, ItemId, Signature,
};
use crate::jir::types::{
    HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary,
    PointerForm, StructCandidate, StructMeta, TypeDescriptor,
};
use crate::jir::{OriginId, StrId};
use mires_object::index_vec::IndexVec;

const U32: TypeId = TypeId(1);
const U8: TypeId = TypeId(2);
const SLICE: TypeId = TypeId(3);
const REF_SLICE: TypeId = TypeId(4);
const NO_ORIGIN: OriginId = OriginId(0);

/// `u32`, `u8`, `[u8]` and `&[u8]`: enough for a bounds check over a slice.
fn table() -> TypeTable {
    let mut table = TypeTable::new();
    let js = |int: Option<IntFacts>, peeled: TypeId| {
        let mut facts = JsFacts::plain(peeled);
        if let Some(int) = int {
            facts.shape = JsShape::Int(int);
        }
        facts
    };
    let unsigned = |bits: u32| {
        Some(IntFacts {
            signed: false,
            width: IntWidth::from_bits(bits).unwrap(),
        })
    };
    let sized = LayoutFacts::unknown(true);
    table.insert(TypeDescriptor {
        id: U32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: sized,
        js: js(unsigned(32), U32),
    });
    table.insert(TypeDescriptor {
        id: U8,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: sized,
        js: js(unsigned(8), U8),
    });
    table.insert(TypeDescriptor {
        id: SLICE,
        name: None,
        kind: TypeKind::Slice(U8),
        layout: LayoutFacts::default(),
        js: js(None, SLICE),
    });
    let mut slice_ref = js(None, REF_SLICE);
    slice_ref.shape = JsShape::Pointer(PointerForm::FatSlice);
    table.insert(TypeDescriptor {
        id: REF_SLICE,
        name: None,
        kind: TypeKind::Reference {
            pointee: SLICE,
            mutable: false,
        },
        layout: sized,
        js: slice_ref,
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
            result: U32,
        },
    )
}

/// `FuncBuilder::finish` with the JavaScript parameter count synced.
fn finished(b: FuncBuilder) -> Func {
    let mut func = b.finish();
    func.sig.abi.parameters = func.params().len() as u16;
    func
}

fn constant(b: &mut FuncBuilder, block: RBlockId, value: u128) -> ValueId {
    b.op(
        block,
        OpKind::Const(ConstTree::Scalar {
            bits: value,
            width: IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    )
}

fn metadata(b: &mut FuncBuilder, block: RBlockId, slice: ValueId) -> ValueId {
    b.op(
        block,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: slice,
            ty: REF_SLICE,
        },
        U32,
        NO_ORIGIN,
    )
}

fn compare(b: &mut FuncBuilder, block: RBlockId, op: BinaryOp, l: ValueId, r: ValueId) -> ValueId {
    b.op(block, OpKind::Binary { op, l, r, ty: U32 }, U32, NO_ORIGIN)
}

fn bounds_assert(b: &mut FuncBuilder, block: RBlockId, index: ValueId, length: ValueId) {
    let cond = compare(b, block, BinaryOp::Lt, index, length);
    b.effect(
        block,
        OpKind::Assert {
            cond,
            expected: true,
            msg: RAssertMessage::BoundsCheck { length, index },
            track_caller: CallerLocation::None,
        },
        NO_ORIGIN,
    );
}

fn asserts(func: &Func) -> usize {
    func.blocks
        .iter()
        .flat_map(|block| block.all_ops())
        .filter(|op| matches!(op.kind, OpKind::Assert { .. }))
        .count()
}

fn effect_call(b: &mut FuncBuilder, block: RBlockId) {
    b.effect(
        block,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 9,
                    },
                    instantiation: 0,
                },
                link_name: StrId(0),
            },
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        NO_ORIGIN,
    );
}

/// A kept block parameter does not hide the exact length of the slice view passed to it.
#[test]
fn a_slice_view_length_flows_through_a_block_parameter() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let source = b.param(REF_SLICE, NO_ORIGIN);
    let body = b.block();
    let slice = b.block_param(body, REF_SLICE, NO_ORIGIN);
    let sixteen = constant(&mut b, entry, 16);
    let view = b.op(
        entry,
        OpKind::SliceView {
            ptr: source,
            len: sixteen,
        },
        REF_SLICE,
        NO_ORIGIN,
    );
    b.terminate(entry, RTerm::Goto(BlockTarget::new(body, vec![view])));
    let length = metadata(&mut b, body, slice);
    let fifteen = constant(&mut b, body, 15);
    bounds_assert(&mut b, body, fifteen, length);
    let zero = constant(&mut b, body, 0);
    b.terminate(body, RTerm::Return(Some(zero)));
    let mut func = finished(b);
    let mut witnesses = WitnessBatch::new();

    assert_eq!(run(&mut func, &table(), &mut witnesses).asserts_removed, 1);
    assert_eq!(asserts(&func), 0);
    assert!(matches!(
        witnesses.anchored.as_slice(),
        [AnchoredWitness::BoundsRemoved {
            fact: BoundsFact::Numeric(bound),
            ..
        }] if bound.index_hi() == 15 && bound.length_lo() == 16
    ));
}

/// A fixed `[from..to]` projection exposes its literal width to the bounds proof.
#[test]
fn a_fixed_subslice_has_an_exact_length() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let source = b.param(REF_SLICE, NO_ORIGIN);
    let view = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(source),
            path: vec![
                Proj::Deref,
                Proj::Subslice {
                    from: 2,
                    to: 6,
                    from_end: false,
                },
            ],
            mutable: false,
        },
        REF_SLICE,
        NO_ORIGIN,
    );
    let length = metadata(&mut b, entry, view);
    let three = constant(&mut b, entry, 3);
    bounds_assert(&mut b, entry, three, length);
    let zero = constant(&mut b, entry, 0);
    b.terminate(entry, RTerm::Return(Some(zero)));
    let mut func = finished(b);

    assert_eq!(
        run(&mut func, &table(), &mut WitnessBatch::new()).asserts_removed,
        1
    );
    assert_eq!(asserts(&func), 0);
}

/// An end-relative subslice keeps the exact source length minus its two fixed trims.
#[test]
fn an_end_relative_subslice_propagates_its_trimmed_length() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let source = b.param(REF_SLICE, NO_ORIGIN);
    let sixteen = constant(&mut b, entry, 16);
    let source = b.op(
        entry,
        OpKind::SliceView {
            ptr: source,
            len: sixteen,
        },
        REF_SLICE,
        NO_ORIGIN,
    );
    let view = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(source),
            path: vec![
                Proj::Deref,
                Proj::Subslice {
                    from: 1,
                    to: 2,
                    from_end: true,
                },
            ],
            mutable: false,
        },
        REF_SLICE,
        NO_ORIGIN,
    );
    let length = metadata(&mut b, entry, view);
    let twelve = constant(&mut b, entry, 12);
    bounds_assert(&mut b, entry, twelve, length);
    let zero = constant(&mut b, entry, 0);
    b.terminate(entry, RTerm::Return(Some(zero)));
    let mut func = finished(b);

    assert_eq!(
        run(&mut func, &table(), &mut WitnessBatch::new()).asserts_removed,
        1
    );
    assert_eq!(asserts(&func), 0);
}

/// `i & 7` against a constant length 8: the intervals alone prove the check.
#[test]
fn a_masked_index_against_a_constant_length_is_numeric() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let i = b.param(U32, NO_ORIGIN);
    let seven = constant(&mut b, entry, 7);
    let masked = compare(&mut b, entry, BinaryOp::BitAnd, i, seven);
    let eight = constant(&mut b, entry, 8);
    bounds_assert(&mut b, entry, masked, eight);
    let ret = constant(&mut b, entry, 0);
    b.terminate(entry, RTerm::Return(Some(ret)));
    let mut func = finished(b);
    let mut witnesses = WitnessBatch::new();

    assert_eq!(run(&mut func, &table(), &mut witnesses).asserts_removed, 1);
    assert_eq!(asserts(&func), 0);
    assert!(matches!(
        witnesses.anchored.as_slice(),
        [AnchoredWitness::BoundsRemoved {
            fact: BoundsFact::Numeric(bound),
            ..
        }] if bound.index_hi() == 7 && bound.length_lo() == 8
    ));
    witnesses.check(&func, &table()).expect("witness checks");
}

#[test]
fn a_constant_mask_bounds_an_unknown_operand() {
    assert_eq!(
        bitand_transfer(None, Some(Iv::point(15)), width_max(32)),
        Iv::try_new(0, 15).expect("0 <= 15")
    );
    assert_eq!(
        bitand_transfer(Some(Iv::point(7)), None, width_max(32)),
        Iv::try_new(0, 7).expect("0 <= 7")
    );
    assert_eq!(Iv::try_new(5, 3), None);
}

/// The guarded-body shape: `if i < s.len() { s[i] }`, with the assert re-reading the
/// length through a second `PtrMetadata`. Value numbering equates the two reads and the
/// edge fact proves the assert.
fn guarded(effectful: bool) -> (Func, WitnessBatch, u32) {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let i = b.param(U32, NO_ORIGIN);
    let s = b.param(REF_SLICE, NO_ORIGIN);
    let body = b.block();
    let exit = b.block();
    let n = metadata(&mut b, entry, s);
    let guard = compare(&mut b, entry, BinaryOp::Lt, i, n);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: guard,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(body),
        },
    );
    if effectful {
        effect_call(&mut b, body);
    }
    let len2 = metadata(&mut b, body, s);
    bounds_assert(&mut b, body, i, len2);
    let one = constant(&mut b, body, 1);
    b.terminate(body, RTerm::Return(Some(one)));
    let zero = constant(&mut b, exit, 0);
    b.terminate(exit, RTerm::Return(Some(zero)));
    let mut func = finished(b);
    let mut witnesses = WitnessBatch::new();
    let removed = run(&mut func, &table(), &mut witnesses).asserts_removed;
    (func, witnesses, removed)
}

/// The dominating guard removes the assert, and the witness re-checks.
#[test]
fn a_dominating_guard_removes_the_assert() {
    let (func, witnesses, removed) = guarded(false);
    assert_eq!(removed, 1);
    assert_eq!(asserts(&func), 0);
    assert!(matches!(
        witnesses.anchored.as_slice(),
        [AnchoredWitness::BoundsRemoved {
            fact: BoundsFact::Dominating {
                offset_index: 0,
                offset_fact: 0,
                strict: true,
                ..
            },
            ..
        }]
    ));
    witnesses.check(&func, &table()).expect("witness checks");
}

/// An observable op between the guard and the assert refuses the removal (the ruling's
/// letter: a call may do anything, including changing what a length re-read would see).
#[test]
fn an_observable_op_between_keeps_the_assert() {
    let (func, witnesses, removed) = guarded(true);
    assert_eq!(removed, 0);
    assert_eq!(asserts(&func), 1);
    assert!(witnesses.is_empty());
}

/// A corrupted bounds witness fails its independent check.
#[test]
fn a_corrupted_bounds_witness_is_rejected() {
    let (func, mut witnesses, removed) = guarded(false);
    assert_eq!(removed, 1);
    for witness in &mut witnesses.anchored {
        if let AnchoredWitness::BoundsRemoved { fact, .. } = witness {
            *fact = BoundsFact::Dominating {
                guard: super::super::witness::GuardSite {
                    block: RBlockId(0),
                    cond: ValueId(0),
                },
                offset_index: 5,
                offset_fact: 1,
                strict: false,
            };
        }
    }
    assert!(witnesses.check(&func, &table()).is_err());
}

/// The chunked-guard shape: `i` bounded, guard `i + 2 <= n`, asserts on `i`, `i + 1` and
/// `i + 2`. The first two are covered (`k < 2`), the third is not.
#[test]
fn a_le_guard_covers_smaller_offsets_only() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let x = b.param(U32, NO_ORIGIN);
    let s = b.param(REF_SLICE, NO_ORIGIN);
    let body = b.block();
    let exit = b.block();
    // i = x & 0xffff bounds the base so `i + k` certifiably cannot wrap.
    let mask_c = constant(&mut b, entry, 0xffff);
    let i = compare(&mut b, entry, BinaryOp::BitAnd, x, mask_c);
    let n = metadata(&mut b, entry, s);
    let two = constant(&mut b, entry, 2);
    let i2 = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: i,
            r: two,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let guard = compare(&mut b, entry, BinaryOp::Le, i2, n);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: guard,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(body),
        },
    );
    let one = constant(&mut b, body, 1);
    let i1 = b.op(
        body,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: i,
            r: one,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let len2 = metadata(&mut b, body, s);
    bounds_assert(&mut b, body, i, len2); // k = 0 < 2: removed
    bounds_assert(&mut b, body, i1, len2); // k = 1 < 2: removed
    let two_b = constant(&mut b, body, 2);
    let i2b = b.op(
        body,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: i,
            r: two_b,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    bounds_assert(&mut b, body, i2b, len2); // k = 2, not < 2: stays
    let ret = constant(&mut b, body, 0);
    b.terminate(body, RTerm::Return(Some(ret)));
    let zero = constant(&mut b, exit, 0);
    b.terminate(exit, RTerm::Return(Some(zero)));
    let mut func = finished(b);
    let mut witnesses = WitnessBatch::new();

    assert_eq!(run(&mut func, &table(), &mut witnesses).asserts_removed, 2);
    assert_eq!(asserts(&func), 1, "the k = 2 assert stays");
    witnesses.check(&func, &table()).expect("witness checks");
}

/// A length read from a different slice proves nothing.
#[test]
fn a_different_slice_length_proves_nothing() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let i = b.param(U32, NO_ORIGIN);
    let s = b.param(REF_SLICE, NO_ORIGIN);
    let t = b.param(REF_SLICE, NO_ORIGIN);
    let body = b.block();
    let exit = b.block();
    let n = metadata(&mut b, entry, s);
    let guard = compare(&mut b, entry, BinaryOp::Lt, i, n);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: guard,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(body),
        },
    );
    let other = metadata(&mut b, body, t);
    bounds_assert(&mut b, body, i, other);
    let one = constant(&mut b, body, 1);
    b.terminate(body, RTerm::Return(Some(one)));
    let zero = constant(&mut b, exit, 0);
    b.terminate(exit, RTerm::Return(Some(zero)));
    let mut func = finished(b);

    assert_eq!(
        run(&mut func, &table(), &mut WitnessBatch::new()).asserts_removed,
        0
    );
    assert_eq!(asserts(&func), 1);
}

/// The counted-loop shape the fixture compiles to: `while i + 4 <= n` over a slice, the
/// body indexing `s[i]`. The back-edge refinement bounds `i` by the slice-length cap, the
/// widening round converges, and the peel certificate holds.
#[test]
fn a_counted_loop_guard_removes_the_body_assert() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let s = b.param(REF_SLICE, NO_ORIGIN);
    let header = b.block();
    let i = b.block_param(header, U32, NO_ORIGIN);
    let body = b.block();
    let exit = b.block();
    let zero = constant(&mut b, entry, 0);
    let n = metadata(&mut b, entry, s);
    b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![zero])));
    let four = constant(&mut b, header, 4);
    let stepped = b.op(
        header,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: i,
            r: four,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let guard = compare(&mut b, header, BinaryOp::Le, stepped, n);
    b.terminate(
        header,
        RTerm::Switch {
            scrut: guard,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(body),
        },
    );
    let len2 = metadata(&mut b, body, s);
    bounds_assert(&mut b, body, i, len2);
    // The increment is a fresh `i + 4`, as MIR spells it; value numbering has to see it as
    // the guard's `stepped`.
    let four_b = constant(&mut b, body, 4);
    let next = b.op(
        body,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: i,
            r: four_b,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
    let ret = constant(&mut b, exit, 0);
    b.terminate(exit, RTerm::Return(Some(ret)));
    let mut func = finished(b);
    let mut witnesses = WitnessBatch::new();

    assert_eq!(run(&mut func, &table(), &mut witnesses).asserts_removed, 1);
    assert_eq!(asserts(&func), 0);
    witnesses.check(&func, &table()).expect("witness checks");
}

/// A length carried unchanged through a loop header remains the same numbered scalar fact.
#[test]
fn an_unchanged_loop_carried_length_keeps_its_exact_fact() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let header = b.block();
    let i = b.block_param(header, U32, NO_ORIGIN);
    let length = b.block_param(header, U32, NO_ORIGIN);
    let body = b.block();
    let exit = b.block();
    let zero = constant(&mut b, entry, 0);
    let sixteen = constant(&mut b, entry, 16);
    b.terminate(
        entry,
        RTerm::Goto(BlockTarget::new(header, vec![zero, sixteen])),
    );

    let fifteen = constant(&mut b, header, 15);
    bounds_assert(&mut b, header, fifteen, length);
    let one = constant(&mut b, header, 1);
    let keep_going = compare(&mut b, header, BinaryOp::Lt, i, one);
    b.terminate(
        header,
        RTerm::Switch {
            scrut: keep_going,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(body),
        },
    );
    let next = b.op(
        body,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: i,
            r: one,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b.terminate(
        body,
        RTerm::Goto(BlockTarget::new(header, vec![next, length])),
    );
    let ret = constant(&mut b, exit, 0);
    b.terminate(exit, RTerm::Return(Some(ret)));
    let mut func = finished(b);

    assert_eq!(
        run(&mut func, &table(), &mut WitnessBatch::new()).asserts_removed,
        1
    );
    assert_eq!(asserts(&func), 0);
}

/// The same loop with a call in the body keeps its assert: the establishment-free cycle
/// through the body carries an observable op.
#[test]
fn a_counted_loop_with_a_call_keeps_the_assert() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let s = b.param(REF_SLICE, NO_ORIGIN);
    let header = b.block();
    let i = b.block_param(header, U32, NO_ORIGIN);
    let body = b.block();
    let exit = b.block();
    let zero = constant(&mut b, entry, 0);
    let n = metadata(&mut b, entry, s);
    b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![zero])));
    let four = constant(&mut b, header, 4);
    let stepped = b.op(
        header,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: i,
            r: four,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let guard = compare(&mut b, header, BinaryOp::Le, stepped, n);
    b.terminate(
        header,
        RTerm::Switch {
            scrut: guard,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(body),
        },
    );
    effect_call(&mut b, body);
    let len2 = metadata(&mut b, body, s);
    bounds_assert(&mut b, body, i, len2);
    let four_b = constant(&mut b, body, 4);
    let next = b.op(
        body,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: i,
            r: four_b,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
    let ret = constant(&mut b, exit, 0);
    b.terminate(exit, RTerm::Return(Some(ret)));
    let mut func = finished(b);

    assert_eq!(
        run(&mut func, &table(), &mut WitnessBatch::new()).asserts_removed,
        0
    );
    assert_eq!(asserts(&func), 1);
}

#[test]
fn an_aligned_slice_prefix_folds_only_its_two_proven_relations() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let length = b.param(U32, NO_ORIGIN);
    let chunk = constant(&mut b, entry, 16);
    let remainder = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Rem,
            l: length,
            r: chunk,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let prefix = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Sub,
            l: length,
            r: remainder,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let zero = constant(&mut b, entry, 0);
    let below_zero = compare(&mut b, entry, BinaryOp::Lt, prefix, zero);
    let within_length = compare(&mut b, entry, BinaryOp::Le, prefix, length);
    // Equality is not implied: when `length` is a multiple of 16 it holds, otherwise it does
    // not. Keeping this comparison is the guard against turning the rule into a theorem
    // prover by accident.
    let maybe_equal = compare(&mut b, entry, BinaryOp::Eq, prefix, length);
    b.terminate(entry, RTerm::Return(Some(within_length)));
    let mut func = finished(b);
    let mut witnesses = WitnessBatch::new();

    let stats = run(&mut func, &table(), &mut witnesses);
    assert_eq!(
        stats,
        RangeStats {
            asserts_removed: 0,
            comparisons_folded: 2,
        }
    );
    let kind = |value| {
        func.blocks[RBlockId(0)]
            .plain_ops
            .iter()
            .find(|op| op.result == Some(value))
            .map(|op| &op.kind)
            .expect("the value remains defined")
    };
    assert!(matches!(
        kind(below_zero),
        OpKind::Const(ConstTree::Scalar { bits: 0, .. })
    ));
    assert!(matches!(
        kind(within_length),
        OpKind::Const(ConstTree::Scalar { bits: 1, .. })
    ));
    assert!(matches!(
        kind(maybe_equal),
        OpKind::Binary {
            op: BinaryOp::Eq,
            ..
        }
    ));
    witnesses.check(&func, &table()).expect("witness checks");
}

#[test]
fn a_dominating_constant_bound_removes_smaller_constant_asserts() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let s = b.param(REF_SLICE, NO_ORIGIN);
    let body = b.block();
    let exit = b.block();
    let len = metadata(&mut b, entry, s);
    let fifteen = constant(&mut b, entry, 15);
    let guard = compare(&mut b, entry, BinaryOp::Lt, fifteen, len);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: guard,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(body),
        },
    );
    let len2 = metadata(&mut b, body, s);
    for k in [0u128, 1, 7, 15, 16] {
        let idx = constant(&mut b, body, k);
        bounds_assert(&mut b, body, idx, len2);
    }
    let ret = constant(&mut b, body, 1);
    b.terminate(body, RTerm::Return(Some(ret)));
    let zero = constant(&mut b, exit, 0);
    b.terminate(exit, RTerm::Return(Some(zero)));
    let mut func = finished(b);
    let mut witnesses = WitnessBatch::new();

    assert_eq!(run(&mut func, &table(), &mut witnesses).asserts_removed, 4);
    assert_eq!(asserts(&func), 1, "16 < len is not implied by 15 < len");
    witnesses.check(&func, &table()).expect("witness checks");
}

#[test]
fn a_dominating_ge_or_eq_constant_bound_removes_constant_asserts() {
    for (op, expected_case, len_bound) in [
        (BinaryOp::Ge, 1u128, 16u128),
        (BinaryOp::Lt, 0, 16), // !(len < 16)
        (BinaryOp::Eq, 1, 16), // len == 16
    ] {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let s = b.param(REF_SLICE, NO_ORIGIN);
        let body = b.block();
        let exit = b.block();
        let len = metadata(&mut b, entry, s);
        let bound = constant(&mut b, entry, len_bound);
        let guard = compare(&mut b, entry, op, len, bound);
        let (cases, default) = if expected_case == 1 {
            (vec![SwitchCase::bare(0, exit)], BlockTarget::bare(body))
        } else {
            (vec![SwitchCase::bare(0, body)], BlockTarget::bare(exit))
        };
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: guard,
                scrut_ty: U32,
                cases,
                default,
            },
        );
        for k in [0u128, 15, 16] {
            let idx = constant(&mut b, body, k);
            bounds_assert(&mut b, body, idx, len);
        }
        let ret = constant(&mut b, body, 1);
        b.terminate(body, RTerm::Return(Some(ret)));
        let zero = constant(&mut b, exit, 0);
        b.terminate(exit, RTerm::Return(Some(zero)));
        let mut func = finished(b);
        let mut witnesses = WitnessBatch::new();

        assert_eq!(run(&mut func, &table(), &mut witnesses).asserts_removed, 2);
        assert_eq!(asserts(&func), 1, "16 < len stays");
        witnesses.check(&func, &table()).expect("witness checks");
    }
}

#[test]
fn a_switch_matched_constant_length_removes_constant_asserts() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let s = b.param(REF_SLICE, NO_ORIGIN);
    let body = b.block();
    let exit = b.block();
    let len = metadata(&mut b, entry, s);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: len,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(16, body)],
            default: BlockTarget::bare(exit),
        },
    );
    for k in [0u128, 15, 16] {
        let idx = constant(&mut b, body, k);
        bounds_assert(&mut b, body, idx, len);
    }
    let ret = constant(&mut b, body, 1);
    b.terminate(body, RTerm::Return(Some(ret)));
    let zero = constant(&mut b, exit, 0);
    b.terminate(exit, RTerm::Return(Some(zero)));
    let mut func = finished(b);
    let mut witnesses = WitnessBatch::new();

    assert_eq!(run(&mut func, &table(), &mut witnesses).asserts_removed, 2);
    assert_eq!(asserts(&func), 1);
    witnesses.check(&func, &table()).expect("witness checks");
}

fn str_and_raw_table() -> (TypeTable, TypeId, TypeId, TypeId) {
    const RAW_U8: TypeId = TypeId(5);
    const STR: TypeId = TypeId(6);
    const REF_STR: TypeId = TypeId(7);

    let mut tbl = table();
    let make = |id, kind, pointer_form: Option<PointerForm>| TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::unknown(id != STR),
        js: JsFacts {
            shape: pointer_form.map_or(JsShape::Plain, JsShape::Pointer),
            ..JsFacts::plain(id)
        },
    };
    tbl.insert(make(
        RAW_U8,
        TypeKind::RawPointer {
            pointee: U8,
            mutable: false,
        },
        None,
    ));
    tbl.insert(make(STR, TypeKind::Str, None));
    tbl.insert(make(
        REF_STR,
        TypeKind::Reference {
            pointee: STR,
            mutable: false,
        },
        Some(PointerForm::FatSlice),
    ));
    (tbl, RAW_U8, STR, REF_STR)
}

#[test]
fn peels_raw_parts_byte_slice_ref_and_str_cast_with_interns() {
    let (tbl, raw_u8, _str_ty, ref_str) = str_and_raw_table();
    let mut interns = Interns::default();
    interns.intern_str("slice_from_parts"); // StrId(0)
    interns.intern_str("byte_slice_ref"); // StrId(1)
    interns.intern_str("unknown_runtime"); // StrId(2)

    // Positive: `slice_from_parts(ptr, 16)` -> `byte_slice_ref` -> `&[u8] -> &str` cast -> `PtrMetadata`.
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let ptr = b.param(raw_u8, NO_ORIGIN);
        let sixteen = constant(&mut b, entry, 16);
        let raw_slice = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Runtime {
                    member: StrId(0),
                    sysroot: true,
                },
                args: vec![ptr, sixteen],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::RawParts,
            },
            REF_SLICE,
            NO_ORIGIN,
        );
        let byte_slice = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Runtime {
                    member: StrId(1),
                    sysroot: true,
                },
                args: vec![raw_slice],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            REF_SLICE,
            NO_ORIGIN,
        );
        let as_str = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: byte_slice,
                from: REF_SLICE,
                to: ref_str,
            },
            ref_str,
            NO_ORIGIN,
        );
        let meta = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: as_str,
                ty: ref_str,
            },
            U32,
            NO_ORIGIN,
        );
        let idx15 = constant(&mut b, entry, 15);
        bounds_assert(&mut b, entry, idx15, meta);
        let idx16 = constant(&mut b, entry, 16);
        bounds_assert(&mut b, entry, idx16, meta);
        b.terminate(entry, RTerm::Return(Some(meta)));

        let mut func = finished(b);
        let mut witnesses = WitnessBatch::new();
        let res = run_with_interns_and_facts(&mut func, &tbl, &interns, None, &mut witnesses);
        assert_eq!(res.asserts_removed, 1, "15 < 16 eliminated, 16 < 16 kept");
        assert_eq!(asserts(&func), 1);
        witnesses.check(&func, &tbl).expect("witness checks");
    }

    // Negative controls: `sysroot: false`, `RCallee::Foreign`, and unknown sysroot fn must NOT peel.
    for (label, callee) in [
        (
            "sysroot_false",
            RCallee::Runtime {
                member: StrId(0),
                sysroot: false,
            },
        ),
        (
            "foreign",
            RCallee::Foreign {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 0,
                },
                symbol: StrId(0),
            },
        ),
        (
            "unknown_sysroot",
            RCallee::Runtime {
                member: StrId(2),
                sysroot: true,
            },
        ),
    ] {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let ptr = b.param(raw_u8, NO_ORIGIN);
        let sixteen = constant(&mut b, entry, 16);
        let s = b.op(
            entry,
            OpKind::Call {
                callee,
                args: vec![ptr, sixteen],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::RawParts,
            },
            REF_SLICE,
            NO_ORIGIN,
        );
        let meta = metadata(&mut b, entry, s);
        let idx15 = constant(&mut b, entry, 15);
        bounds_assert(&mut b, entry, idx15, meta);
        b.terminate(entry, RTerm::Return(Some(meta)));
        let mut func = finished(b);
        let mut witnesses = WitnessBatch::new();
        let res = run_with_interns_and_facts(&mut func, &tbl, &interns, None, &mut witnesses);
        assert_eq!(
            res.asserts_removed, 0,
            "{label} must not peel slice_from_parts"
        );
    }
}

#[test]
fn loop_induction_signed_peel_and_local_assert_eliminate_bounds_checks() {
    let tbl = table();
    let interns = Interns::default();

    // 1. Stepped loop `for i in 0..10 { assert(i + 40 < 50); assert(i + 40 < 50); }`
    //    proves `i in [0, 9]` via stepped back-edge refinement and eliminates both asserts
    //    (including when a duplicate local assert follows in the same block).
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let zero = constant(&mut b, entry, 0);
        let one = constant(&mut b, entry, 1);
        let ten = constant(&mut b, entry, 10);
        let forty = constant(&mut b, entry, 40);
        let fifty = constant(&mut b, entry, 50);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![zero])));
        let i = b.block_param(header, U32, NO_ORIGIN);
        let cond = compare(&mut b, header, BinaryOp::Lt, i, ten);
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let idx = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: forty,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        bounds_assert(&mut b, body, idx, fifty);
        bounds_assert(&mut b, body, idx, fifty);
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
        let ret = constant(&mut b, exit, 0);
        b.terminate(exit, RTerm::Return(Some(ret)));

        let mut func = finished(b);
        let mut witnesses = WitnessBatch::new();
        let res = run_with_interns_and_facts(&mut func, &tbl, &interns, None, &mut witnesses);
        assert_eq!(
            res.asserts_removed, 2,
            "both i + 40 < 50 asserts should fold"
        );
        assert_eq!(asserts(&func), 0);
        witnesses.check(&func, &tbl).expect("witness checks");
    }

    // 2. Signed peel across loop `16..64`: `assert(p - 2 < len)` dominates `assert(p - 7 < len)`
    //    and `assert(p - 16 < len)` because widening preserves `lo = 16`, guaranteeing no underflow.
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let slice = b.param(REF_SLICE, NO_ORIGIN);
        let len = metadata(&mut b, entry, slice);
        let c1 = constant(&mut b, entry, 1);
        let c2 = constant(&mut b, entry, 2);
        let c7 = constant(&mut b, entry, 7);
        let c16 = constant(&mut b, entry, 16);
        let c64 = constant(&mut b, entry, 64);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![c16])));
        let p = b.block_param(header, U32, NO_ORIGIN);
        let cond = compare(&mut b, header, BinaryOp::Lt, p, c64);
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let pm2 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: p,
                r: c2,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let pm7 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: p,
                r: c7,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let pm16 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: p,
                r: c16,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        bounds_assert(&mut b, body, pm2, len);
        bounds_assert(&mut b, body, pm7, len);
        bounds_assert(&mut b, body, pm16, len);
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: p,
                r: c1,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
        let ret = constant(&mut b, exit, 0);
        b.terminate(exit, RTerm::Return(Some(ret)));

        let mut func = finished(b);
        let mut witnesses = WitnessBatch::new();
        let res = run_with_interns_and_facts(&mut func, &tbl, &interns, None, &mut witnesses);
        assert_eq!(
            res.asserts_removed, 2,
            "p - 7 < len and p - 16 < len must be eliminated from p - 2 < len"
        );
        assert_eq!(asserts(&func), 1);
        witnesses.check(&func, &tbl).expect("witness checks");
    }
}

#[test]
fn cast_wrapped_duplicate_bounds_check_eliminated_across_field_store() {
    let mut tbl = table();
    const USIZE: TypeId = TypeId(20);
    const REF_MUT_U32: TypeId = TypeId(21);
    tbl.insert(TypeDescriptor {
        id: USIZE,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: LayoutFacts::unknown(true),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(USIZE)
        },
    });
    tbl.insert(TypeDescriptor {
        id: REF_MUT_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: true,
        },
        layout: LayoutFacts::unknown(true),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(REF_MUT_U32)
        },
    });

    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let g = b.param(U32, NO_ORIGIN);
    let s = b.param(REF_SLICE, NO_ORIGIN);
    let field_ptr = b.param(REF_MUT_U32, NO_ORIGIN);
    let len1 = metadata(&mut b, entry, s);
    let t = b.op(
        entry,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: g,
            from: U32,
            to: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );
    bounds_assert(&mut b, entry, t, len1);
    // Non-Vec scalar StoreThrough cannot change slice length!
    b.effect(
        entry,
        OpKind::StoreThrough {
            ptr: field_ptr,
            v: g,
        },
        NO_ORIGIN,
    );
    let len2 = metadata(&mut b, entry, s);
    let j = b.op(
        entry,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: g,
            from: U32,
            to: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );
    bounds_assert(&mut b, entry, j, len2);
    let zero = constant(&mut b, entry, 0);
    b.terminate(entry, RTerm::Return(Some(zero)));
    let mut func = finished(b);
    let mut witnesses = WitnessBatch::new();

    assert_eq!(run(&mut func, &tbl, &mut witnesses).asserts_removed, 1);
    assert_eq!(asserts(&func), 1);
    witnesses.check(&func, &tbl).expect("witness checks");
}

#[test]
fn bitmask_one_shl_exact_alloc_len_eliminates_and_adversarial_cases_keep() {
    let mut tbl = table();
    const VEC_U8: TypeId = TypeId(30);
    const REF_VEC_U8: TypeId = TypeId(31);
    tbl.insert(TypeDescriptor {
        id: VEC_U8,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 77,
            },
            args: vec![U8],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..Default::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(VEC_U8)
        },
    });
    tbl.insert(TypeDescriptor {
        id: REF_VEC_U8,
        name: None,
        kind: TypeKind::Reference {
            pointee: VEC_U8,
            mutable: false,
        },
        layout: LayoutFacts::unknown(true),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..JsFacts::plain(REF_VEC_U8)
        },
    });

    // Positive: `len = 1 << mb`, `mask = len - 1`, `v = nv_zeroed(len)`, `sl = v.as_slice()`, `x & mask < sl.len()`.
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let x = b.param(U32, NO_ORIGIN);
        let mb = b.param(U32, NO_ORIGIN);
        let one = constant(&mut b, entry, 1);
        let len = compare(&mut b, entry, BinaryOp::Shl, one, mb);
        let mask_v = compare(&mut b, entry, BinaryOp::Sub, len, one);
        let cell = b.cell(VEC_U8, false, NO_ORIGIN);
        b.effect(entry, OpKind::CellAlloc(cell), NO_ORIGIN);
        let vec_v = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 1,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![len],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecFromElemZeroed),
            },
            VEC_U8,
            NO_ORIGIN,
        );
        b.effect(entry, OpKind::CellStore { cell, v: vec_v }, NO_ORIGIN);
        let vref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: false,
            },
            REF_VEC_U8,
            NO_ORIGIN,
        );
        let sl = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 2,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![vref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecAsSlice),
            },
            REF_SLICE,
            NO_ORIGIN,
        );
        let meta = metadata(&mut b, entry, sl);
        let idx = compare(&mut b, entry, BinaryOp::BitAnd, x, mask_v);
        bounds_assert(&mut b, entry, idx, meta);
        let zero = constant(&mut b, entry, 0);
        b.terminate(entry, RTerm::Return(Some(zero)));
        let mut func = finished(b);
        let mut witnesses = WitnessBatch::new();
        assert_eq!(run(&mut func, &tbl, &mut witnesses).asserts_removed, 1);
        assert_eq!(asserts(&func), 0);
        assert!(matches!(
            witnesses.anchored.as_slice(),
            [AnchoredWitness::BoundsRemoved {
                fact: BoundsFact::Bitmask { .. },
                ..
            }]
        ));
        witnesses.check(&func, &tbl).expect("witness checks");
    }

    // Adversarial A: `mask = sl.len() - 1` when `sl.len()` may be `0` -> MUST keep assert!
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let x = b.param(U32, NO_ORIGIN);
        let s = b.param(REF_SLICE, NO_ORIGIN);
        let n = metadata(&mut b, entry, s);
        let one = constant(&mut b, entry, 1);
        let mask_v = compare(&mut b, entry, BinaryOp::Sub, n, one);
        let idx = compare(&mut b, entry, BinaryOp::BitAnd, x, mask_v);
        bounds_assert(&mut b, entry, idx, n);
        let zero = constant(&mut b, entry, 0);
        b.terminate(entry, RTerm::Return(Some(zero)));
        let mut func = finished(b);
        assert_eq!(
            run(&mut func, &tbl, &mut WitnessBatch::new()).asserts_removed,
            0
        );
        assert_eq!(asserts(&func), 1);
    }

    // Adversarial B: wrong mask `x & len` (not `len - 1`) with `len = 1 << mb` -> MUST keep assert!
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let x = b.param(U32, NO_ORIGIN);
        let mb = b.param(U32, NO_ORIGIN);
        let one = constant(&mut b, entry, 1);
        let len = compare(&mut b, entry, BinaryOp::Shl, one, mb);
        let idx = compare(&mut b, entry, BinaryOp::BitAnd, x, len);
        bounds_assert(&mut b, entry, idx, len);
        let zero = constant(&mut b, entry, 0);
        b.terminate(entry, RTerm::Return(Some(zero)));
        let mut func = finished(b);
        assert_eq!(
            run(&mut func, &tbl, &mut WitnessBatch::new()).asserts_removed,
            0
        );
        assert_eq!(asserts(&func), 1);
    }
}

#[test]
fn monotone_arena_eliminates_always_valid_and_requires_sentinel_guard() {
    use crate::analysis::arena::ArenaInvariant;
    use crate::jir::types::{FieldDescriptor, FieldKey};

    let mut tbl = table();
    const NODE_TY: TypeId = TypeId(40);
    const SLICE_NODE: TypeId = TypeId(41);
    const REF_SLICE_NODE: TypeId = TypeId(42);
    const REF_U32: TypeId = TypeId(43);
    const NODE_DEF: DefinitionId = DefinitionId {
        crate_id: 42,
        local_hash: 1,
    };
    let mk_js = |peeled, pf: Option<PointerForm>| JsFacts {
        shape: pf.map_or(JsShape::Plain, JsShape::Pointer),
        ..JsFacts::plain(peeled)
    };
    tbl.insert(TypeDescriptor {
        id: NODE_TY,
        name: None,
        kind: TypeKind::Adt {
            def: NODE_DEF,
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: U32,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js(NODE_TY, None),
    });
    tbl.insert(TypeDescriptor {
        id: SLICE_NODE,
        name: None,
        kind: TypeKind::Slice(NODE_TY),
        layout: LayoutFacts::default(),
        js: mk_js(SLICE_NODE, None),
    });
    tbl.insert(TypeDescriptor {
        id: REF_SLICE_NODE,
        name: None,
        kind: TypeKind::Reference {
            pointee: SLICE_NODE,
            mutable: false,
        },
        layout: LayoutFacts::unknown(true),
        js: mk_js(REF_SLICE_NODE, Some(PointerForm::FatSlice)),
    });
    tbl.insert(TypeDescriptor {
        id: REF_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: false,
        },
        layout: LayoutFacts::unknown(true),
        js: mk_js(REF_U32, Some(PointerForm::Slot)),
    });

    let mut facts = ProgramBoundsFacts::default();
    let mut fields = BTreeMap::new();
    fields.insert(0, ArenaFieldKind::AlwaysValid);
    fields.insert(
        1,
        ArenaFieldKind::ValidOrSentinel {
            sentinel: u32::MAX as u128,
        },
    );
    facts.arenas.insert(
        NODE_DEF,
        ArenaInvariant {
            elem_def: NODE_DEF,
            fields,
            holder_fields: BTreeSet::new(),
        },
    );

    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let nodes = b.param(REF_SLICE_NODE, NO_ORIGIN);
    let idx = b.param(U32, NO_ORIGIN);
    let len = b.op(
        entry,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: nodes,
            ty: REF_SLICE_NODE,
        },
        U32,
        NO_ORIGIN,
    );
    let prev_ref = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(nodes),
            path: vec![
                Proj::Deref,
                Proj::Index(idx),
                Proj::Field { field: 0, ty: U32 },
            ],
            mutable: false,
        },
        REF_U32,
        NO_ORIGIN,
    );
    let prev = b.op(entry, OpKind::Deref(prev_ref), U32, NO_ORIGIN);
    let next_z_ref = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(nodes),
            path: vec![
                Proj::Deref,
                Proj::Index(idx),
                Proj::Field { field: 1, ty: U32 },
            ],
            mutable: false,
        },
        REF_U32,
        NO_ORIGIN,
    );
    let next_z = b.op(entry, OpKind::Deref(next_z_ref), U32, NO_ORIGIN);

    // 1. AlwaysValid field `prev` -> eliminated without guard.
    bounds_assert(&mut b, entry, prev, len);
    // 2. Adversarial: ValidOrSentinel field `next_z` WITHOUT `!= u32::MAX` guard -> MUST STAY!
    bounds_assert(&mut b, entry, next_z, len);

    let sent = constant(&mut b, entry, u32::MAX as u128);
    let ne = compare(&mut b, entry, BinaryOp::Ne, next_z, sent);
    let guarded_blk = b.block();
    let exit_blk = b.block();
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: ne,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, exit_blk)],
            default: BlockTarget::bare(guarded_blk),
        },
    );
    // 3. ValidOrSentinel field `next_z` WITH dominating `!= u32::MAX` guard -> eliminated!
    bounds_assert(&mut b, guarded_blk, next_z, len);
    let one = constant(&mut b, guarded_blk, 1);
    b.terminate(guarded_blk, RTerm::Return(Some(one)));
    let zero = constant(&mut b, exit_blk, 0);
    b.terminate(exit_blk, RTerm::Return(Some(zero)));

    let mut func = finished(b);
    let mut witnesses = WitnessBatch::new();
    let res = run_with_facts(&mut func, &tbl, &facts, &mut witnesses);
    assert_eq!(
        res.asserts_removed, 2,
        "AlwaysValid and guarded ValidOrSentinel removed; unguarded ValidOrSentinel stays"
    );
    assert_eq!(asserts(&func), 1);
    witnesses
        .check_with_context(&func, &tbl, Some(&facts))
        .expect("MonotoneArena witnesses must verify");
}

#[test]
fn downward_bound_skips_deleted_assert_witness_and_stays_checkable() {
    let tbl = table();
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let slice = b.param(REF_SLICE, NO_ORIGIN);
    let idx = b.param(U32, NO_ORIGIN);
    let len = metadata(&mut b, entry, slice);
    let guard = compare(&mut b, entry, BinaryOp::Lt, idx, len);

    let guarded = b.block();
    let header = b.block();
    let body = b.block();
    let exit = b.block();

    // Entry switches on `idx < len` into `guarded` (establishing a live `Site::Edge`).
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: guard,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(1, guarded)],
            default: BlockTarget::bare(exit),
        },
    );

    // `guarded` also carries a redundant `Assert(idx < len)` that `range` deletes earlier in RPO
    // before entering `header`. `DownwardBound` must NOT cite that deleted `Site::Assert` as its
    // witness site; it must skip it and select the live `Site::Edge` instead.
    bounds_assert(&mut b, guarded, idx, len);
    b.terminate(guarded, RTerm::Goto(BlockTarget::new(header, vec![idx])));

    let j = b.block_param(header, U32, NO_ORIGIN);
    let zero = constant(&mut b, header, 0);
    let j_pos = compare(&mut b, header, BinaryOp::Lt, zero, j);
    b.terminate(
        header,
        RTerm::Switch {
            scrut: j_pos,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(1, body)],
            default: BlockTarget::bare(exit),
        },
    );

    let one = constant(&mut b, body, 1);
    let j_prev = b.op(
        body,
        OpKind::Binary {
            op: BinaryOp::Sub,
            l: j,
            r: one,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    bounds_assert(&mut b, body, j_prev, len);
    b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![j_prev])));

    let ret = constant(&mut b, exit, 0);
    b.terminate(exit, RTerm::Return(Some(ret)));

    let mut func = finished(b);
    let mut witnesses = WitnessBatch::new();
    let res = run(&mut func, &tbl, &mut witnesses);
    assert_eq!(
        res.asserts_removed, 2,
        "both the pre-loop redundant assert and the downward-loop assert should be removed"
    );
    assert_eq!(asserts(&func), 0);
    witnesses
        .check(&func, &tbl)
        .expect("DownwardBound witnesses must skip deleted asserts and verify cleanly");
}

/// The corpus property test, exactly [`super::dce`]'s: every fixture function the pass changes
/// still verifies and still means the same thing under the interpreter — and a wrongly removed
/// bounds check is exactly the kind of change it sees, as a `Trap::Assert` on one side only.
#[cfg(test)]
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

    const SETS: usize = 4;
    const STEPS: u64 = 5_000;

    #[derive(Default)]
    struct Counts {
        functions: usize,
        changed: usize,
        removed: u32,
        agreed: usize,
        skipped: usize,
        verify_failures: Vec<String>,
        mismatches: Vec<String>,
    }

    #[test]
    fn range_preserves_fixture_semantics() {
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
            "range property: {} functions, {} changed, {} asserts removed, {} argument sets \
             agreed, {} skipped, {} verify failures, {} mismatches",
            counts.functions,
            counts.changed,
            counts.removed,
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
        ssa::check::require_fixtures(counts.functions, "range property");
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
            let range = super::run(&mut after, table, &mut super::WitnessBatch::new());
            if !range.changed() {
                continue;
            }
            counts.changed += 1;
            counts.removed += range.asserts_removed + range.comparisons_folded;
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
#[expect(
    clippy::too_many_lines,
    reason = "constructs full arena-backed ProgramBoundsFacts IR fixture and executes TV cases"
)]
fn translation_validation_range_with_program_bounds_facts_preserves_semantics() {
    use crate::analysis::arena::{ArenaFieldKind, ArenaInvariant, ProgramBoundsFacts};
    use crate::jir::interns::{Interns, StrId};
    use crate::jir::repr::{Proj, Root};
    use crate::jir::types::{FieldDescriptor, FieldKey};

    const BOOL_TY: TypeId = TypeId(44);
    const NODE_TY: TypeId = TypeId(40);
    const SLICE_NODE: TypeId = TypeId(41);
    const REF_SLICE_NODE: TypeId = TypeId(42);
    const REF_U32: TypeId = TypeId(43);
    const ARR_NODE: TypeId = TypeId(45);
    const NODE_DEF: DefinitionId = DefinitionId {
        crate_id: 42,
        local_hash: 1,
    };

    let mut interns = Interns::new();
    for desc in table().iter() {
        interns.intern_type(desc.clone());
    }
    let mk_js = |peeled, pf: Option<PointerForm>| JsFacts {
        shape: pf.map_or(JsShape::Plain, JsShape::Pointer),
        ..JsFacts::plain(peeled)
    };
    interns.intern_type(TypeDescriptor {
        id: BOOL_TY,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: mk_js(BOOL_TY, None),
    });
    let node_fields = vec![
        FieldDescriptor {
            key: FieldKey::Index(0),
            ty: U32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Index(1),
            ty: U32,
            offset: 4,
        },
    ];
    interns.intern_type(TypeDescriptor {
        id: NODE_TY,
        name: None,
        kind: TypeKind::Adt {
            def: NODE_DEF,
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::from(node_fields),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js(NODE_TY, None),
    });
    interns.intern_type(TypeDescriptor {
        id: SLICE_NODE,
        name: None,
        kind: TypeKind::Slice(NODE_TY),
        layout: LayoutFacts::default(),
        js: mk_js(SLICE_NODE, None),
    });
    interns.intern_type(TypeDescriptor {
        id: REF_SLICE_NODE,
        name: None,
        kind: TypeKind::Reference {
            pointee: SLICE_NODE,
            mutable: false,
        },
        layout: LayoutFacts::unknown(true),
        js: mk_js(REF_SLICE_NODE, Some(PointerForm::FatSlice)),
    });
    interns.intern_type(TypeDescriptor {
        id: REF_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: false,
        },
        layout: LayoutFacts::unknown(true),
        js: mk_js(REF_U32, Some(PointerForm::Slot)),
    });
    interns.intern_type(TypeDescriptor {
        id: ARR_NODE,
        name: None,
        kind: TypeKind::Array {
            element: NODE_TY,
            length: 2,
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js(ARR_NODE, None),
    });

    let mut facts = ProgramBoundsFacts::default();
    let mut fields = BTreeMap::new();
    fields.insert(0, ArenaFieldKind::AlwaysValid);
    fields.insert(
        1,
        ArenaFieldKind::ValidOrSentinel {
            sentinel: u32::MAX as u128,
        },
    );
    facts.arenas.insert(
        NODE_DEF,
        ArenaInvariant {
            elem_def: NODE_DEF,
            fields,
            holder_fields: BTreeSet::new(),
        },
    );

    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 777,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![REF_SLICE_NODE, U32],
            result: U32,
        },
    );
    let entry = FuncBuilder::ENTRY;
    let nodes = b.param(REF_SLICE_NODE, NO_ORIGIN);
    let idx = b.param(U32, NO_ORIGIN);
    let len = b.op(
        entry,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: nodes,
            ty: REF_SLICE_NODE,
        },
        U32,
        NO_ORIGIN,
    );
    let prev_ref = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(nodes),
            path: vec![
                Proj::Deref,
                Proj::Index(idx),
                Proj::Field { field: 0, ty: U32 },
            ],
            mutable: false,
        },
        REF_U32,
        NO_ORIGIN,
    );
    let prev = b.op(entry, OpKind::Deref(prev_ref), U32, NO_ORIGIN);
    let next_ref = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(nodes),
            path: vec![
                Proj::Deref,
                Proj::Index(idx),
                Proj::Field { field: 1, ty: U32 },
            ],
            mutable: false,
        },
        REF_U32,
        NO_ORIGIN,
    );
    let next = b.op(entry, OpKind::Deref(next_ref), U32, NO_ORIGIN);

    // 1. AlwaysValid field `prev < len` assert -> eliminated via `ProgramBoundsFacts`!
    let prev_lt = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: prev,
            r: len,
            ty: U32,
        },
        BOOL_TY,
        NO_ORIGIN,
    );
    b.effect(
        entry,
        OpKind::Assert {
            cond: prev_lt,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: len,
                index: prev,
            },
            track_caller: CallerLocation::None,
        },
        NO_ORIGIN,
    );

    // 2. Guarded ValidOrSentinel `next != u32::MAX` -> `next < len` assert eliminated!
    let sent = constant(&mut b, entry, u32::MAX as u128);
    let ne = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Ne,
            l: next,
            r: sent,
            ty: U32,
        },
        BOOL_TY,
        NO_ORIGIN,
    );
    let guarded = b.block();
    let exit = b.block();
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: ne,
            scrut_ty: BOOL_TY,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(guarded),
        },
    );
    let next_lt = b.op(
        guarded,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: next,
            r: len,
            ty: U32,
        },
        BOOL_TY,
        NO_ORIGIN,
    );
    b.effect(
        guarded,
        OpKind::Assert {
            cond: next_lt,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: len,
                index: next,
            },
            track_caller: CallerLocation::None,
        },
        NO_ORIGIN,
    );
    let target_ref = b.op(
        guarded,
        OpKind::BorrowView {
            root: Root::Value(nodes),
            path: vec![
                Proj::Deref,
                Proj::Index(next),
                Proj::Field { field: 0, ty: U32 },
            ],
            mutable: false,
        },
        REF_U32,
        NO_ORIGIN,
    );
    let target_prev = b.op(guarded, OpKind::Deref(target_ref), U32, NO_ORIGIN);
    b.terminate(guarded, RTerm::Return(Some(target_prev)));
    b.terminate(exit, RTerm::Return(Some(prev)));

    let before = b.finish();
    before.verify(&interns.types).expect("pre verify");
    let mut after = before.clone();
    let mut witnesses = WitnessBatch::new();
    let res = run_with_facts(&mut after, &interns.types, &facts, &mut witnesses);
    assert_eq!(res.asserts_removed, 2, "both arena bounds checks removed");
    witnesses
        .check_with_interns(&after, &interns.types, Some(&interns), Some(&facts))
        .expect("ProgramBoundsFacts witnesses must verify");

    let mk_node = |a: u32, b: u32| mires_interp::Value::Aggregate {
        ty: NODE_TY,
        variant: 0,
        fields: vec![
            mires_interp::Value::from_int(u128::from(a), mires_interp::IntWidth::W32, false),
            mires_interp::Value::from_int(u128::from(b), mires_interp::IntWidth::W32, false),
        ],
    };
    let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
        Err(mires_interp::Trap::Hook("unexpected".to_owned()))
    };
    let hooks = mires_interp::Hooks::new(&hook);
    let cases: Vec<mires_interp::InputCase> = vec![
        // Node 0: prev=1 (valid), next=1 (valid non-sentinel) -> takes guarded branch!
        Box::new(move |heap| {
            let arr = mires_interp::Value::Aggregate {
                ty: ARR_NODE,
                variant: 0,
                fields: vec![mk_node(1, 1), mk_node(0, u32::MAX)],
            };
            let id = heap.alloc(arr);
            vec![
                mires_interp::Value::Slice {
                    buf: mires_interp::Location::root(id),
                    off: 0,
                    len: 2,
                },
                mires_interp::Value::from_int(0, mires_interp::IntWidth::W32, false),
            ]
        }),
        // Node 1: prev=0 (valid), next=u32::MAX (sentinel) -> takes exit branch!
        Box::new(move |heap| {
            let arr = mires_interp::Value::Aggregate {
                ty: ARR_NODE,
                variant: 0,
                fields: vec![mk_node(1, 1), mk_node(0, u32::MAX)],
            };
            let id = heap.alloc(arr);
            vec![
                mires_interp::Value::Slice {
                    buf: mires_interp::Location::root(id),
                    off: 0,
                    len: 2,
                },
                mires_interp::Value::from_int(1, mires_interp::IntWidth::W32, false),
            ]
        }),
    ];
    mires_interp::compare_funcs(&before, &after, &interns.types, &interns, &hooks, &cases)
        .expect("range elimination with ProgramBoundsFacts must preserve observable semantics");
}

/// Regression test (`lyon_tessellation` under `MIRES_WITNESS_STRICT=1`): when MIR GVN reuses a
/// dominating `cond = (0 < cell_load_1)` boolean across blocks while the second `Assert`'s
/// diagnostic `BoundsCheck { length: cell_load_2, index: 0 }` payload holds a fresh `CellLoad`,
/// the removed-assert witness must record `cond`'s actual proven operands `(0, cell_load_1)`
/// rather than the unrelated diagnostic payload `cell_load_2`.
#[test]
fn witness_records_cond_operands_when_msg_payload_reloads_cell() {
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let init_len = b.param(U32, NO_ORIGIN);
    let len_cell = b.cell(U32, false, NO_ORIGIN);
    b.effect(
        entry,
        OpKind::CellStore {
            cell: len_cell,
            v: init_len,
        },
        NO_ORIGIN,
    );
    let zero1 = constant(&mut b, entry, 0);
    let len1 = b.op(entry, OpKind::CellLoad(len_cell), U32, NO_ORIGIN);
    let cond = compare(&mut b, entry, BinaryOp::Lt, zero1, len1);
    b.effect(
        entry,
        OpKind::Assert {
            cond,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: len1,
                index: zero1,
            },
            track_caller: CallerLocation::None,
        },
        NO_ORIGIN,
    );

    let next = b.block();
    b.terminate(entry, RTerm::Goto(BlockTarget::bare(next)));

    // Dominated block reuses `cond` (`zero1 < len1`), while `BoundsCheck` message carries fresh
    // `len2 = CellLoad(len_cell)` and `zero2 = 0`.
    let len2 = b.op(next, OpKind::CellLoad(len_cell), U32, NO_ORIGIN);
    let zero2 = constant(&mut b, next, 0);
    b.effect(
        next,
        OpKind::Assert {
            cond,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: len2,
                index: zero2,
            },
            track_caller: CallerLocation::None,
        },
        NO_ORIGIN,
    );
    b.terminate(next, RTerm::Return(Some(len2)));

    let mut func = finished(b);
    let tbl = table();
    let mut witnesses = WitnessBatch::new();
    let stats = run(&mut func, &tbl, &mut witnesses);
    assert_eq!(stats.asserts_removed, 1);
    assert_eq!(asserts(&func), 1);
    assert!(matches!(
        witnesses.anchored.as_slice(),
        [AnchoredWitness::BoundsRemoved {
            block,
            index,
            length,
            fact: BoundsFact::Numeric(bound),
        }] if *block == next
            && *index == zero1
            && *length == len1
            && bound.index_hi() == 0
            && bound.length_lo() == 1
    ));
    witnesses
        .check(&func, &tbl)
        .expect("witness must verify against cond's operands");
}

fn table_with_bool_and_signed() -> (Interns, TypeId, TypeId, TypeId) {
    const BOOL_TY: TypeId = TypeId(10);
    const I8_TY: TypeId = TypeId(11);
    const I32_TY: TypeId = TypeId(12);
    let mut interns = Interns::new();
    for desc in table().iter() {
        interns.intern_type(desc.clone());
    }
    let mk_js = |int: Option<IntFacts>, id: TypeId| JsFacts {
        shape: int.map_or(JsShape::Plain, JsShape::Int),
        ..JsFacts::plain(id)
    };
    interns.intern_type(TypeDescriptor {
        id: BOOL_TY,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: mk_js(None, BOOL_TY),
    });
    for (id, width, bytes) in [
        (I8_TY, mires_object::jir::types::IntWidth::W8, 1u64),
        (I32_TY, mires_object::jir::types::IntWidth::W32, 4u64),
    ] {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width,
            },
            layout: LayoutFacts::sized(bytes, std::num::NonZeroU64::new(bytes).unwrap()),
            js: mk_js(
                Some(IntFacts {
                    signed: true,
                    width,
                }),
                id,
            ),
        });
    }
    (interns, BOOL_TY, I8_TY, I32_TY)
}

#[test]
fn masked_subrange_comparisons_and_switches_fold_with_valid_witnesses_and_interp() {
    let (interns, bool_ty, _, _) = table_with_bool_and_signed();
    let tbl = &interns.types;

    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let b_param = b.param(U32, NO_ORIGIN);
    let ok1 = b.block();
    let ok2 = b.block();
    let ok3 = b.block();
    let panic1 = b.block();
    let panic2 = b.block();
    let panic3 = b.block();

    // `d = b & 32767` -> Iv(0, 32767); `g = d + 8` -> Iv(8, 32775).
    let mask_c = constant(&mut b, entry, 32767);
    let d = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l: b_param,
            r: mask_c,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let eight = constant(&mut b, entry, 8);
    let g = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: d,
            r: eight,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    // 1. `g < d` is statically false (non-wrapping `d + 8 > d`).
    let c1 = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: g,
            r: d,
            ty: U32,
        },
        bool_ty,
        NO_ORIGIN,
    );
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: c1,
            scrut_ty: bool_ty,
            cases: vec![SwitchCase::bare(0, ok1)],
            default: BlockTarget::bare(panic1),
        },
    );

    // 2. `g <= 33026` is statically true (`hi(g) = 32775 <= 33026`).
    let bound_c = constant(&mut b, ok1, 33026);
    let c2 = b.op(
        ok1,
        OpKind::Binary {
            op: BinaryOp::Le,
            l: g,
            r: bound_c,
            ty: U32,
        },
        bool_ty,
        NO_ORIGIN,
    );
    b.terminate(
        ok1,
        RTerm::Switch {
            scrut: c2,
            scrut_ty: bool_ty,
            cases: vec![SwitchCase::bare(0, panic2)],
            default: BlockTarget::bare(ok2),
        },
    );

    // 3. `(g - d) == 8` is statically true (`peel` proves `g - d` has point interval `[8, 8]`).
    let diff = b.op(
        ok2,
        OpKind::Binary {
            op: BinaryOp::Sub,
            l: g,
            r: d,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let c3 = b.op(
        ok2,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: diff,
            r: eight,
            ty: U32,
        },
        bool_ty,
        NO_ORIGIN,
    );
    b.terminate(
        ok2,
        RTerm::Switch {
            scrut: c3,
            scrut_ty: bool_ty,
            cases: vec![SwitchCase::bare(0, panic3)],
            default: BlockTarget::bare(ok3),
        },
    );

    b.terminate(ok3, RTerm::Return(Some(g)));
    for (pblk, code) in [(panic1, 101), (panic2, 102), (panic3, 103)] {
        let k = constant(&mut b, pblk, code);
        b.terminate(pblk, RTerm::Return(Some(k)));
    }

    let before = finished(b);
    before.verify(tbl).expect("pre verify");
    let mut after = before.clone();
    let mut witnesses = WitnessBatch::new();
    let stats = run(&mut after, tbl, &mut witnesses);

    assert_eq!(stats.asserts_removed, 0);
    assert_eq!(stats.comparisons_folded, 3);
    assert_eq!(
        after.blocks[entry].term,
        RTerm::Goto(BlockTarget::bare(ok1))
    );
    assert_eq!(after.blocks[ok1].term, RTerm::Goto(BlockTarget::bare(ok2)));
    assert_eq!(after.blocks[ok2].term, RTerm::Goto(BlockTarget::bare(ok3)));
    after.verify(tbl).expect("post verify");
    witnesses
        .check(&after, tbl)
        .expect("all ConstFold and BranchFold witnesses must check");

    let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
        Err(mires_interp::Trap::Hook("unexpected".to_owned()))
    };
    let hooks = mires_interp::Hooks::new(&hook);
    let cases: Vec<mires_interp::InputCase> = [0u32, 1, 32766, 32767, 32768, 65535, u32::MAX]
        .into_iter()
        .map(|v| -> mires_interp::InputCase {
            Box::new(move |_| {
                vec![mires_interp::Value::from_int(
                    u128::from(v),
                    mires_interp::IntWidth::W32,
                    false,
                )]
            })
        })
        .collect();
    mires_interp::compare_funcs(&before, &after, tbl, &interns, &hooks, &cases)
        .expect("folded subrange checks must preserve exact semantics");
}

#[test]
fn unsigned_wrapping_add_does_not_fold_overflow_comparison() {
    let (interns, bool_ty, _, _) = table_with_bool_and_signed();
    let tbl = &interns.types;

    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let x = b.param(U32, NO_ORIGIN);
    let ok = b.block();
    let wrapped = b.block();
    let eight = constant(&mut b, entry, 8);
    let g = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x,
            r: eight,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    // Unbounded `x`: when `x = u32::MAX`, `g = 7 < x`, so `g < x` MUST NOT fold!
    let ovf = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: g,
            r: x,
            ty: U32,
        },
        bool_ty,
        NO_ORIGIN,
    );
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: ovf,
            scrut_ty: bool_ty,
            cases: vec![SwitchCase::bare(0, ok)],
            default: BlockTarget::bare(wrapped),
        },
    );
    let z = constant(&mut b, ok, 0);
    b.terminate(ok, RTerm::Return(Some(z)));
    let one = constant(&mut b, wrapped, 1);
    b.terminate(wrapped, RTerm::Return(Some(one)));

    let mut after = finished(b);
    let mut witnesses = WitnessBatch::new();
    let stats = run(&mut after, tbl, &mut witnesses);
    assert_eq!(stats, RangeStats::default());
    assert!(matches!(after.blocks[entry].term, RTerm::Switch { .. }));
    assert!(witnesses.is_empty());
}

#[test]
fn interval_out_of_range_switch_folds_directly_to_default_with_witness() {
    let (interns, _, _, _) = table_with_bool_and_signed();
    let tbl = &interns.types;

    // 1. Out-of-range cases `{0, 1, 7}` on `g in [8, 32775]` fold directly to `default`.
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let x = b.param(U32, NO_ORIGIN);
        let a = b.block();
        let c = b.block();
        let def = b.block();
        let m = constant(&mut b, entry, 32767);
        let d = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: x,
                r: m,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let eight = constant(&mut b, entry, 8);
        let g = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: d,
                r: eight,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: g,
                scrut_ty: U32,
                cases: vec![
                    SwitchCase::bare(0, a),
                    SwitchCase::bare(1, c),
                    SwitchCase::bare(7, a),
                ],
                default: BlockTarget::bare(def),
            },
        );
        let ka = constant(&mut b, a, 10);
        b.terminate(a, RTerm::Return(Some(ka)));
        let kc = constant(&mut b, c, 20);
        b.terminate(c, RTerm::Return(Some(kc)));
        b.terminate(def, RTerm::Return(Some(g)));

        let before = finished(b);
        let mut after = before.clone();
        let mut witnesses = WitnessBatch::new();
        let stats = run(&mut after, tbl, &mut witnesses);
        assert_eq!(stats.comparisons_folded, 1);
        assert_eq!(
            after.blocks[entry].term,
            RTerm::Goto(BlockTarget::bare(def))
        );
        after.verify(tbl).expect("post verify");
        witnesses
            .check(&after, tbl)
            .expect("BranchFold witness checks");

        let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
            Err(mires_interp::Trap::Hook("unexpected".to_owned()))
        };
        let hooks = mires_interp::Hooks::new(&hook);
        let cases: Vec<mires_interp::InputCase> = [0u32, 7, 8, 32767, u32::MAX]
            .into_iter()
            .map(|v| -> mires_interp::InputCase {
                Box::new(move |_| {
                    vec![mires_interp::Value::from_int(
                        u128::from(v),
                        mires_interp::IntWidth::W32,
                        false,
                    )]
                })
            })
            .collect();
        mires_interp::compare_funcs(&before, &after, tbl, &interns, &hooks, &cases)
            .expect("out-of-range switch fold preserves semantics");
    }

    // 2. Boundary case `8` IS in `[8, 32775]`, so switch MUST NOT fold.
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let x = b.param(U32, NO_ORIGIN);
        let hit = b.block();
        let def = b.block();
        let m = constant(&mut b, entry, 32767);
        let d = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: x,
                r: m,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let eight = constant(&mut b, entry, 8);
        let g = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: d,
                r: eight,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: g,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(8, hit)],
                default: BlockTarget::bare(def),
            },
        );
        let kh = constant(&mut b, hit, 1);
        b.terminate(hit, RTerm::Return(Some(kh)));
        let kd = constant(&mut b, def, 2);
        b.terminate(def, RTerm::Return(Some(kd)));

        let mut func = finished(b);
        let mut witnesses = WitnessBatch::new();
        let stats = run(&mut func, tbl, &mut witnesses);
        assert_eq!(stats, RangeStats::default());
        assert!(matches!(func.blocks[entry].term, RTerm::Switch { .. }));
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "unit test builds signed interval comparison and wrap-boundary soundness fixtures"
)]
fn signed_interval_comparisons_and_wrap_boundaries_are_sound() {
    let (interns, bool_ty, i8_ty, i32_ty) = table_with_bool_and_signed();
    let tbl = &interns.types;

    // 1. Positive signed folding: `d = x & 32767` (i32) -> SIv(0, 32767), `g = d + 8` -> SIv(8, 32775).
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 71,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: vec![i32_ty],
                result: i32_ty,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let x = b.param(i32_ty, NO_ORIGIN);
        let ok1 = b.block();
        let ok2 = b.block();
        let dead = b.block();

        let mask_c = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 32767,
                width: IntWidth::W32,
            }),
            i32_ty,
            NO_ORIGIN,
        );
        let d = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: x,
                r: mask_c,
                ty: i32_ty,
            },
            i32_ty,
            NO_ORIGIN,
        );
        let eight = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 8,
                width: IntWidth::W32,
            }),
            i32_ty,
            NO_ORIGIN,
        );
        let g = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: d,
                r: eight,
                ty: i32_ty,
            },
            i32_ty,
            NO_ORIGIN,
        );
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            i32_ty,
            NO_ORIGIN,
        );
        let neg_check = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: g,
                r: zero,
                ty: i32_ty,
            },
            bool_ty,
            NO_ORIGIN,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: neg_check,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase::bare(0, ok1)],
                default: BlockTarget::bare(dead),
            },
        );

        // Signed switch with negative/small cases `{-1, 0, 7}` -> all outside `[8, 32775]`.
        b.terminate(
            ok1,
            RTerm::Switch {
                scrut: g,
                scrut_ty: i32_ty,
                cases: vec![
                    SwitchCase::bare((-1i32) as u32 as u128, dead),
                    SwitchCase::bare(0, dead),
                    SwitchCase::bare(7, dead),
                ],
                default: BlockTarget::bare(ok2),
            },
        );
        b.terminate(ok2, RTerm::Return(Some(g)));
        let err_v = b.op(
            dead,
            OpKind::Const(ConstTree::Scalar {
                bits: (-1i32) as u32 as u128,
                width: IntWidth::W32,
            }),
            i32_ty,
            NO_ORIGIN,
        );
        b.terminate(dead, RTerm::Return(Some(err_v)));

        let before = finished(b);
        let mut after = before.clone();
        let mut witnesses = WitnessBatch::new();
        let stats = run(&mut after, tbl, &mut witnesses);
        assert_eq!(stats.comparisons_folded, 2);
        assert_eq!(
            after.blocks[entry].term,
            RTerm::Goto(BlockTarget::bare(ok1))
        );
        assert_eq!(after.blocks[ok1].term, RTerm::Goto(BlockTarget::bare(ok2)));
        after.verify(tbl).expect("post verify");
        witnesses
            .check(&after, tbl)
            .expect("signed witnesses check");

        let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
            Err(mires_interp::Trap::Hook("unexpected".to_owned()))
        };
        let hooks = mires_interp::Hooks::new(&hook);
        let cases: Vec<mires_interp::InputCase> = [i32::MIN, -1, 0, 7, 32767, i32::MAX]
            .into_iter()
            .map(|v| -> mires_interp::InputCase {
                Box::new(move |_| {
                    vec![mires_interp::Value::from_int(
                        (v as u32) as u128,
                        mires_interp::IntWidth::W32,
                        true,
                    )]
                })
            })
            .collect();
        mires_interp::compare_funcs(&before, &after, tbl, &interns, &hooks, &cases)
            .expect("signed interval folds preserve exact semantics");
    }

    // 2. Signed i8 wrap edge cases: `x + 1 > x` (wraps at 127 -> -128) and `(x & -1) >= 0` MUST NOT fold.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 72,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: vec![i8_ty],
                result: bool_ty,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let x = b.param(i8_ty, NO_ORIGIN);
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            i8_ty,
            NO_ORIGIN,
        );
        let y = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: x,
                r: one,
                ty: i8_ty,
            },
            i8_ty,
            NO_ORIGIN,
        );
        let gt = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Gt,
                l: y,
                r: x,
                ty: i8_ty,
            },
            bool_ty,
            NO_ORIGIN,
        );
        let neg_one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0xff,
                width: IntWidth::W8,
            }),
            i8_ty,
            NO_ORIGIN,
        );
        let masked_neg = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: x,
                r: neg_one,
                ty: i8_ty,
            },
            i8_ty,
            NO_ORIGIN,
        );
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            i8_ty,
            NO_ORIGIN,
        );
        let nonneg = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Ge,
                l: masked_neg,
                r: zero,
                ty: i8_ty,
            },
            bool_ty,
            NO_ORIGIN,
        );
        let combined = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: gt,
                r: nonneg,
                ty: bool_ty,
            },
            bool_ty,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(Some(combined)));

        let mut func = finished(b);
        let mut witnesses = WitnessBatch::new();
        let stats = run(&mut func, tbl, &mut witnesses);
        assert_eq!(
            stats,
            RangeStats::default(),
            "signed overflow and negative bitmask must stay unfolded"
        );
        assert!(witnesses.is_empty());
    }
}

#[test]
fn sibling_branch_narrowing_never_leaks_across_gvn_classes() {
    let (interns, bool_ty, _, _) = table_with_bool_and_signed();
    let tbl = &interns.types;

    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 73,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature::default(),
            arguments: vec![U32, bool_ty],
            result: U32,
        },
    );
    let entry = FuncBuilder::ENTRY;
    let x = b.param(U32, NO_ORIGIN);
    let cond = b.param(bool_ty, NO_ORIGIN);
    let bb_then = b.block();
    let bb_narrow = b.block();
    let bb_then_exit = b.block();
    let bb_wide = b.block();
    let bb_wide_yes = b.block();
    let bb_wide_no = b.block();

    b.terminate(
        entry,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: bool_ty,
            cases: vec![SwitchCase::bare(0, bb_wide)],
            default: BlockTarget::bare(bb_then),
        },
    );

    // `bb_then` narrows `x < 10`, then `bb_narrow` computes `a = x + 1` (`Iv(1, 10)`) and `a < 100`.
    let ten = constant(&mut b, bb_then, 10);
    let guard = b.op(
        bb_then,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: x,
            r: ten,
            ty: U32,
        },
        bool_ty,
        NO_ORIGIN,
    );
    b.terminate(
        bb_then,
        RTerm::Switch {
            scrut: guard,
            scrut_ty: bool_ty,
            cases: vec![SwitchCase::bare(0, bb_then_exit)],
            default: BlockTarget::bare(bb_narrow),
        },
    );
    let one_a = constant(&mut b, bb_narrow, 1);
    let a = b.op(
        bb_narrow,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x,
            r: one_a,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let hundred_a = constant(&mut b, bb_narrow, 100);
    let a_lt = b.op(
        bb_narrow,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: a,
            r: hundred_a,
            ty: U32,
        },
        bool_ty,
        NO_ORIGIN,
    );
    let ret_a = b.op(
        bb_narrow,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: a_lt,
            from: bool_ty,
            to: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b.terminate(bb_narrow, RTerm::Return(Some(ret_a)));
    let zero_exit = constant(&mut b, bb_then_exit, 0);
    b.terminate(bb_then_exit, RTerm::Return(Some(zero_exit)));

    // Sibling `bb_wide` has unbounded `x`, computes the congruent expression `b_sum = x + 1`,
    // and branches on `b_sum < 100` — MUST NOT borrow `bb_narrow`'s narrowed interval!
    let one_b = constant(&mut b, bb_wide, 1);
    let b_sum = b.op(
        bb_wide,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x,
            r: one_b,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let hundred_b = constant(&mut b, bb_wide, 100);
    let b_lt = b.op(
        bb_wide,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: b_sum,
            r: hundred_b,
            ty: U32,
        },
        bool_ty,
        NO_ORIGIN,
    );
    b.terminate(
        bb_wide,
        RTerm::Switch {
            scrut: b_lt,
            scrut_ty: bool_ty,
            cases: vec![SwitchCase::bare(0, bb_wide_no)],
            default: BlockTarget::bare(bb_wide_yes),
        },
    );
    let k_yes = constant(&mut b, bb_wide_yes, 11);
    b.terminate(bb_wide_yes, RTerm::Return(Some(k_yes)));
    let k_no = constant(&mut b, bb_wide_no, 22);
    b.terminate(bb_wide_no, RTerm::Return(Some(k_no)));

    let before = finished(b);
    let mut after = before.clone();
    let mut witnesses = WitnessBatch::new();
    let stats = run(&mut after, tbl, &mut witnesses);

    // Only `a_lt` in `bb_narrow` folds; `b_lt` and `bb_wide`'s switch MUST stay intact.
    assert_eq!(stats.comparisons_folded, 1);
    assert!(matches!(after.blocks[bb_wide].term, RTerm::Switch { .. }));
    after.verify(tbl).expect("post verify");
    witnesses.check(&after, tbl).expect("witnesses check");

    let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
        Err(mires_interp::Trap::Hook("unexpected".to_owned()))
    };
    let hooks = mires_interp::Hooks::new(&hook);
    let cases: Vec<mires_interp::InputCase> = vec![
        Box::new(|_| {
            vec![
                mires_interp::Value::from_int(5, mires_interp::IntWidth::W32, false),
                mires_interp::Value::Bool(true),
            ]
        }),
        Box::new(|_| {
            vec![
                mires_interp::Value::from_int(500, mires_interp::IntWidth::W32, false),
                mires_interp::Value::Bool(false),
            ]
        }),
        Box::new(|_| {
            vec![
                mires_interp::Value::from_int(5, mires_interp::IntWidth::W32, false),
                mires_interp::Value::Bool(false),
            ]
        }),
    ];
    mires_interp::compare_funcs(&before, &after, tbl, &interns, &hooks, &cases)
        .expect("sibling branch narrowing must never miscompile");
}

#[test]
fn mutated_ssa_native_vec_never_folds_bounds_check_to_false() {
    let mut tbl = table();
    const VEC_U8: TypeId = TypeId(70);
    tbl.insert(TypeDescriptor {
        id: VEC_U8,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 201,
            },
            args: vec![U8],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..Default::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(VEC_U8)
        },
    });
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let cap = b.param(U32, NO_ORIGIN);
    let elem = b.param(U8, NO_ORIGIN);
    let vec_v = b.op(
        entry,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                link_name: mires_object::jir::StrId(0),
            },
            args: vec![cap],
            track_caller: mires_object::jir::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
        },
        VEC_U8,
        NO_ORIGIN,
    );
    b.effect(
        entry,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 2,
                    },
                    instantiation: 0,
                },
                link_name: mires_object::jir::StrId(0),
            },
            args: vec![vec_v, elem],
            track_caller: mires_object::jir::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
        },
        NO_ORIGIN,
    );
    let sl = b.op(
        entry,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 3,
                    },
                    instantiation: 0,
                },
                link_name: mires_object::jir::StrId(0),
            },
            args: vec![vec_v],
            track_caller: mires_object::jir::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
        },
        REF_SLICE,
        NO_ORIGIN,
    );
    let len = b.op(
        entry,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: sl,
            ty: REF_SLICE,
        },
        U32,
        NO_ORIGIN,
    );
    let zero = constant(&mut b, entry, 0);
    let in_bounds = compare(&mut b, entry, BinaryOp::Lt, zero, len);
    b.terminate(entry, RTerm::Return(Some(in_bounds)));

    let mut func = finished(b);
    let mut witnesses = WitnessBatch::new();
    let stats = run(&mut func, &tbl, &mut witnesses);
    assert_eq!(
        stats.comparisons_folded, 0,
        "mutated SSA NativeVec length must not retain stale Const(0) and fold `0 < len` to false"
    );
    func.verify(&tbl).expect("post verify");
}

#[test]
fn affine_const_mul_bounds_elides_chunk_checks_and_rejects_overflow_boundary() {
    let tbl = table();
    let mut interns = Interns::new();
    let wrapping_mul_name = interns.intern_str("wrapping_mul");

    // 1. Positive: `off = 8 * h` hoisted BEFORE `if h < 16`, plus `wrapping_mul(h, 8)` + `7`,
    //    both bounded against constant length 128 (`8 * 15 + 7 = 127 < 128`).
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let body = b.block();
    let exit = b.block();
    let h = b.param(U32, NO_ORIGIN);
    let eight = constant(&mut b, entry, 8);
    let seven = constant(&mut b, entry, 7);
    let sixteen = constant(&mut b, entry, 16);
    let len128 = constant(&mut b, entry, 128);

    // Computed BEFORE `if h < 16`!
    let prod_hoisted = compare(&mut b, entry, BinaryOp::Mul, eight, h);
    let prod_wrap = b.op(
        entry,
        OpKind::Intrinsic {
            name: wrapping_mul_name,
            types: vec![U32],
            fallback: None,
            args: vec![h, eight],
            track_caller: CallerLocation::None,
        },
        U32,
        NO_ORIGIN,
    );
    let guard = compare(&mut b, entry, BinaryOp::Lt, h, sixteen);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: guard,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(body),
        },
    );
    let idx_hi = compare(&mut b, body, BinaryOp::Add, prod_hoisted, seven);
    bounds_assert(&mut b, body, idx_hi, len128);
    let idx_wrap = compare(&mut b, body, BinaryOp::Add, prod_wrap, seven);
    bounds_assert(&mut b, body, idx_wrap, len128);
    let zero = constant(&mut b, body, 0);
    b.terminate(body, RTerm::Return(Some(zero)));
    let one = constant(&mut b, exit, 1);
    b.terminate(exit, RTerm::Return(Some(one)));

    let mut func = finished(b);
    let mut witnesses = WitnessBatch::new();
    let stats = run_with_interns_and_facts(&mut func, &tbl, &interns, None, &mut witnesses);
    assert_eq!(
        stats.asserts_removed, 2,
        "expected both 8*h+7 < 128 and wrapping_mul(h,8)+7 < 128 bounds checks eliminated"
    );
    assert_eq!(asserts(&func), 0);
    witnesses
        .check_with_interns(&func, &tbl, Some(&interns), None)
        .expect("witness checks");

    // 2. Positive (SmiEstimate without Vec): `nonneg_i31_u32_values` proves `8 * h` (h < 16)
    //    fits in `[0, i32::MAX]` while skipping VecLenTracker.
    let smi_vals = nonneg_i31_u32_values(&func, &tbl, &interns, None);
    assert!(
        smi_vals.contains(&idx_hi) && smi_vals.contains(&idx_wrap),
        "SmiEstimate must prove 8 * h + 7 <= i32::MAX"
    );

    // 3. Negative (overflow boundary): `h < 0x2000_0001` (`hi = 0x2000_0000`), `8 * h` wraps to
    //    `0` mod 2^32 (overflows `u32::MAX`!). MUST NOT eliminate `8 * h < 128`!
    let mut ovf = builder();
    let oe = FuncBuilder::ENTRY;
    let ob = ovf.block();
    let ox = ovf.block();
    let oh = ovf.param(U32, NO_ORIGIN);
    let o8 = constant(&mut ovf, oe, 8);
    let o_lim = constant(&mut ovf, oe, 0x2000_0001);
    let o_len = constant(&mut ovf, oe, 128);
    let o_guard = compare(&mut ovf, oe, BinaryOp::Lt, oh, o_lim);
    ovf.terminate(
        oe,
        RTerm::Switch {
            scrut: o_guard,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, ox)],
            default: BlockTarget::bare(ob),
        },
    );
    let o_prod = compare(&mut ovf, ob, BinaryOp::Mul, o8, oh);
    bounds_assert(&mut ovf, ob, o_prod, o_len);
    let oz = constant(&mut ovf, ob, 0);
    ovf.terminate(ob, RTerm::Return(Some(oz)));
    let o1 = constant(&mut ovf, ox, 1);
    ovf.terminate(ox, RTerm::Return(Some(o1)));
    let mut ovf_func = finished(ovf);
    let mut ovf_w = WitnessBatch::new();
    let ovf_stats = run(&mut ovf_func, &tbl, &mut ovf_w);
    assert_eq!(
        ovf_stats.asserts_removed, 0,
        "overflowing 8 * h (hi = 0x2000_0000) MUST NOT elide bounds check"
    );
    assert_eq!(asserts(&ovf_func), 1);

    // 4. Positive (same-block assert before `const * x`): `assert!(h < 16); off = 8 * h; assert!(off < 128)`.
    let mut sb = builder();
    let se = FuncBuilder::ENTRY;
    let sh = sb.param(U32, NO_ORIGIN);
    let s8 = constant(&mut sb, se, 8);
    let s16 = constant(&mut sb, se, 16);
    let s128 = constant(&mut sb, se, 128);
    bounds_assert(&mut sb, se, sh, s16);
    let s_prod = compare(&mut sb, se, BinaryOp::MulUnchecked, sh, s8);
    bounds_assert(&mut sb, se, s_prod, s128);
    let sz = constant(&mut sb, se, 0);
    sb.terminate(se, RTerm::Return(Some(sz)));
    let mut sb_func = finished(sb);
    let mut sb_w = WitnessBatch::new();
    let sb_stats = run(&mut sb_func, &tbl, &mut sb_w);
    assert_eq!(
        sb_stats.asserts_removed, 1,
        "same-block dominating assert!(h < 16) must prove MulUnchecked(h, 8) < 128"
    );
    sb_w.check(&sb_func, &tbl)
        .expect("same-block witness checks");
}

#[test]
fn range_folds_from_fn_scaled_slice_bounds_checks() {
    let tbl = table();
    let mut interns = crate::jir::interns::Interns::new();
    let unchecked_add = interns.intern_str("unchecked_add");
    let wrapping_add = interns.intern_str("wrapping_add");

    // 1. Positive: `for i in 0..16` with `unchecked_add(i, 1)` backedge + scaled slice access
    //    `off = i * 8`, `wrapping_add(off, 7) < 128` and `unchecked_add(off, 7) < 128`.
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let hdr = b.block();
    let body = b.block();
    let exit = b.block();

    let zero = constant(&mut b, entry, 0);
    let one = constant(&mut b, entry, 1);
    let seven = constant(&mut b, entry, 7);
    let eight = constant(&mut b, entry, 8);
    let n16 = constant(&mut b, entry, 16);
    let len128 = constant(&mut b, entry, 128);
    b.terminate(entry, RTerm::Goto(BlockTarget::new(hdr, vec![zero])));

    let i = b.block_param(hdr, U32, NO_ORIGIN);
    let cond = compare(&mut b, hdr, BinaryOp::Lt, i, n16);
    b.terminate(
        hdr,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(body),
        },
    );

    let off = compare(&mut b, body, BinaryOp::Mul, i, eight);
    let idx_wrap = b.op(
        body,
        OpKind::Intrinsic {
            name: wrapping_add,
            types: vec![U32],
            fallback: None,
            args: vec![off, seven],
            track_caller: CallerLocation::None,
        },
        U32,
        NO_ORIGIN,
    );
    let idx_unchk = b.op(
        body,
        OpKind::Intrinsic {
            name: unchecked_add,
            types: vec![U32],
            fallback: None,
            args: vec![off, seven],
            track_caller: CallerLocation::None,
        },
        U32,
        NO_ORIGIN,
    );
    bounds_assert(&mut b, body, idx_wrap, len128);
    bounds_assert(&mut b, body, idx_unchk, len128);
    let next_i = b.op(
        body,
        OpKind::Intrinsic {
            name: unchecked_add,
            types: vec![U32],
            fallback: None,
            args: vec![i, one],
            track_caller: CallerLocation::None,
        },
        U32,
        NO_ORIGIN,
    );
    b.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![next_i])));
    let ret = constant(&mut b, exit, 0);
    b.terminate(exit, RTerm::Return(Some(ret)));

    let mut func = finished(b);
    let mut witnesses = WitnessBatch::new();
    let stats = run_with_interns_and_facts(&mut func, &tbl, &interns, None, &mut witnesses);
    assert_eq!(
        stats.asserts_removed, 2,
        "both wrapping_add(8*i, 7) < 128 and unchecked_add(8*i, 7) < 128 must fold"
    );
    assert_eq!(asserts(&func), 0);
    witnesses
        .check_with_interns(&func, &tbl, Some(&interns), None)
        .expect("from_fn scaled bounds witnesses must replay cleanly");

    // 2. Negative: `wrapping_add` that CAN wrap (`x < u32::MAX`, `wrapping_add(x, 2) < 10`)
    //    MUST NOT eliminate the bounds check!
    let mut ovf = builder();
    let oe = FuncBuilder::ENTRY;
    let ob = ovf.block();
    let ox = ovf.block();
    let x = ovf.param(U32, NO_ORIGIN);
    let lim = constant(&mut ovf, oe, u32::MAX as u128);
    let two = constant(&mut ovf, oe, 2);
    let ten = constant(&mut ovf, oe, 10);
    let guard = compare(&mut ovf, oe, BinaryOp::Lt, x, lim);
    ovf.terminate(
        oe,
        RTerm::Switch {
            scrut: guard,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, ox)],
            default: BlockTarget::bare(ob),
        },
    );
    let wrapped = ovf.op(
        ob,
        OpKind::Intrinsic {
            name: wrapping_add,
            types: vec![U32],
            fallback: None,
            args: vec![x, two],
            track_caller: CallerLocation::None,
        },
        U32,
        NO_ORIGIN,
    );
    bounds_assert(&mut ovf, ob, wrapped, ten);
    let oz = constant(&mut ovf, ob, 0);
    ovf.terminate(ob, RTerm::Return(Some(oz)));
    let o1 = constant(&mut ovf, ox, 1);
    ovf.terminate(ox, RTerm::Return(Some(o1)));
    let mut ovf_func = finished(ovf);
    let mut ovf_w = WitnessBatch::new();
    let ovf_stats = run_with_interns_and_facts(&mut ovf_func, &tbl, &interns, None, &mut ovf_w);
    assert_eq!(
        ovf_stats.asserts_removed, 0,
        "potentially wrapping wrapping_add MUST NOT eliminate bounds check"
    );
    assert_eq!(asserts(&ovf_func), 1);
}

#[test]
fn metadata_param_interval_skips_invariant_backedge_and_sibling_field_mut() {
    use crate::jir::types::{AdtKind, FieldDescriptor, FieldKey};

    const ARR8: TypeId = TypeId(60);
    const REF_ARR8: TypeId = TypeId(61);
    const GUARD_TY: TypeId = TypeId(62);
    const MUT_U32: TypeId = TypeId(63);

    let mut tbl = table();
    let mk_js = |peeled, pf: Option<PointerForm>| JsFacts {
        shape: pf.map_or(JsShape::Plain, JsShape::Pointer),
        ..JsFacts::plain(peeled)
    };
    tbl.insert(TypeDescriptor {
        id: ARR8,
        name: None,
        kind: TypeKind::Array {
            element: U8,
            length: 8,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::MIN),
        js: mk_js(ARR8, None),
    });
    tbl.insert(TypeDescriptor {
        id: REF_ARR8,
        name: None,
        kind: TypeKind::Reference {
            pointee: ARR8,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js(REF_ARR8, Some(PointerForm::Thin)),
    });
    let guard_fields = vec![
        FieldDescriptor {
            key: FieldKey::Index(0),
            ty: REF_SLICE,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Index(1),
            ty: U32,
            offset: 8,
        },
    ];
    tbl.insert(TypeDescriptor {
        id: GUARD_TY,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 99,
                local_hash: 62,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::from(guard_fields),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js(GUARD_TY, None),
    });
    tbl.insert(TypeDescriptor {
        id: MUT_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js(MUT_U32, Some(PointerForm::Slot)),
    });

    // Helper building the loop: `guard = Guard { slice: &[u8; 8], init: 0 }`, `loop_slice` is a
    // self-looping header param initialized from `guard.slice`, and inside the loop body we
    // either mutate sibling field `guard.init` (field 1) OR mutate `guard.slice` (field 0).
    let build_case = |mutate_slice_field: bool| {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();

        let arr_ref = b.param(REF_ARR8, NO_ORIGIN);
        let other_slice = b.param(REF_SLICE, NO_ORIGIN);
        let slice8 = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: arr_ref,
                from: REF_ARR8,
                to: REF_SLICE,
            },
            REF_SLICE,
            NO_ORIGIN,
        );
        let zero = constant(&mut b, entry, 0);
        let one = constant(&mut b, entry, 1);
        let lim8 = constant(&mut b, entry, 8);
        let guard = b.op(
            entry,
            OpKind::Aggregate {
                ty: GUARD_TY,
                variant: 0,
                active_field: None,
                fields: vec![slice8, zero],
            },
            GUARD_TY,
            NO_ORIGIN,
        );
        let g_slice = b.op(
            entry,
            OpKind::Field {
                base: guard,
                variant: None,
                field: 0,
            },
            REF_SLICE,
            NO_ORIGIN,
        );
        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(hdr, vec![zero, g_slice])),
        );

        let i = b.block_param(hdr, U32, NO_ORIGIN);
        let loop_slice = b.block_param(hdr, REF_SLICE, NO_ORIGIN);
        let cond = compare(&mut b, hdr, BinaryOp::Lt, i, lim8);
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );

        let len = metadata(&mut b, body, loop_slice);
        bounds_assert(&mut b, body, i, len);
        let next_i = compare(&mut b, body, BinaryOp::Add, i, one);
        if mutate_slice_field {
            b.effect(
                body,
                OpKind::SetField {
                    base: guard,
                    variant: None,
                    field: 0,
                    v: other_slice,
                },
                NO_ORIGIN,
            );
        } else {
            // Mutate sibling field 1 (both via SetField and via sibling-field `&mut guard.1`).
            b.effect(
                body,
                OpKind::SetField {
                    base: guard,
                    variant: None,
                    field: 1,
                    v: next_i,
                },
                NO_ORIGIN,
            );
            let _sib_ref = b.op(
                body,
                OpKind::BorrowView {
                    root: Root::Value(guard),
                    path: vec![Proj::Field { field: 1, ty: U32 }],
                    mutable: true,
                },
                MUT_U32,
                NO_ORIGIN,
            );
        }
        b.terminate(
            body,
            RTerm::Goto(BlockTarget::new(hdr, vec![next_i, loop_slice])),
        );
        let ret = constant(&mut b, exit, 0);
        b.terminate(exit, RTerm::Return(Some(ret)));
        finished(b)
    };

    // 1. Positive: sibling-field mutation + self-looping slice param proves `len == 8`, removing assert!
    let mut f_ok = build_case(false);
    let mut w_ok = WitnessBatch::new();
    let res_ok = run(&mut f_ok, &tbl, &mut w_ok);
    assert_eq!(
        res_ok.asserts_removed, 1,
        "sibling field mutation and self-looping slice param must still prove i < len == 8"
    );
    assert_eq!(asserts(&f_ok), 0);
    w_ok.check(&f_ok, &tbl)
        .expect("metadata_param_interval witnesses must verify cleanly");

    // 2. Negative: mutating field 0 (`guard.slice`) invalidates peeling -> assert MUST stay!
    let mut f_bad = build_case(true);
    let mut w_bad = WitnessBatch::new();
    let res_bad = run(&mut f_bad, &tbl, &mut w_bad);
    assert_eq!(
        res_bad.asserts_removed, 0,
        "mutating field 0 (guard.slice) MUST NOT peel back to initial [u8; 8] slice"
    );
    assert_eq!(asserts(&f_bad), 1);
}

#[test]
fn gvn_ignores_non_vec_slice_cell_stores() {
    let tbl = table();
    let mut b = builder();
    let e = FuncBuilder::ENTRY;
    let init_slice = b.param(REF_SLICE, NO_ORIGIN);
    let rest_slice = b.param(REF_SLICE, NO_ORIGIN);
    let c = b.cell(REF_SLICE, false, NO_ORIGIN);
    // Initial store of a known-length slice (`len == init_len`) into a non-Vec slice cell,
    // followed by an overwrite with an unknown-length subslice (like `borsh::from_slice`).
    let init_len = b.op(
        e,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: init_slice,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b.effect(
        e,
        OpKind::CellStore {
            cell: c,
            v: init_slice,
        },
        NO_ORIGIN,
    );
    b.effect(
        e,
        OpKind::CellStore {
            cell: c,
            v: rest_slice,
        },
        NO_ORIGIN,
    );
    let reloaded = b.op(e, OpKind::CellLoad(c), REF_SLICE, NO_ORIGIN);
    let cur_len = b.op(
        e,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: reloaded,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let eq = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: cur_len,
            r: init_len,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b.effect(
        e,
        OpKind::Assert {
            cond: eq,
            expected: true,
            msg: mires_object::jir::semantic::AssertMessage::BoundsCheck {
                length: init_len,
                index: cur_len,
            },
            track_caller: CallerLocation::None,
        },
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(cur_len)));

    let mut f = finished(b);
    let mut w = WitnessBatch::new();
    let res = run(&mut f, &tbl, &mut w);
    assert_eq!(
        res.asserts_removed, 0,
        "non-Vec slice cell overwritten with a different slice must not retain stale length"
    );
    assert_eq!(asserts(&f), 1);
}

#[test]
fn mutated_const_aggregate_array_never_folds_element_comparison() {
    use mires_object::jir::semantic::ConstTree;

    let mut tbl = table();
    const ARR_U8: TypeId = TypeId(71);
    const REF_U8: TypeId = TypeId(72);
    const MUT_REF_ARR: TypeId = TypeId(73);
    const BOOL: TypeId = TypeId(74);
    let plain_js = |id: TypeId, pointer_form: Option<PointerForm>| JsFacts {
        shape: pointer_form.map_or(JsShape::Plain, JsShape::Pointer),
        ..JsFacts::plain(id)
    };
    tbl.insert(TypeDescriptor {
        id: ARR_U8,
        name: None,
        kind: TypeKind::Array {
            element: U8,
            length: 4,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..plain_js(ARR_U8, None)
        },
    });
    tbl.insert(TypeDescriptor {
        id: REF_U8,
        name: None,
        kind: TypeKind::Reference {
            pointee: U8,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(REF_U8, Some(PointerForm::Slot)),
    });
    tbl.insert(TypeDescriptor {
        id: MUT_REF_ARR,
        name: None,
        kind: TypeKind::Reference {
            pointee: ARR_U8,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(MUT_REF_ARR, Some(PointerForm::Thin)),
    });
    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: plain_js(BOOL, None),
    });

    let build_case = |mutate_via_borrow: bool| {
        let mut b = builder();
        let e = FuncBuilder::ENTRY;
        let idx = b.param(U32, NO_ORIGIN);
        let arr = b.op(
            e,
            OpKind::Const(ConstTree::Aggregate(vec![
                ConstTree::Scalar {
                    bits: 126,
                    width: IntWidth::W8,
                };
                4
            ])),
            ARR_U8,
            NO_ORIGIN,
        );
        if mutate_via_borrow {
            let mut_ref = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(arr),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_REF_ARR,
                NO_ORIGIN,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 999,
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
        }
        let elem_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: vec![Proj::Index(idx)],
                mutable: false,
            },
            REF_U8,
            NO_ORIGIN,
        );
        let elem = b.op(e, OpKind::Deref(elem_ref), U8, NO_ORIGIN);
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            U8,
            NO_ORIGIN,
        );
        let eq = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: elem,
                r: zero,
                ty: U8,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(eq)));
        finished(b)
    };

    // 1. Negative: mutably borrowed by-value `ConstTree::Aggregate` (`bs58` regression) MUST NOT fold.
    let mut mutated = build_case(true);
    let mut w1 = WitnessBatch::new();
    let s1 = run(&mut mutated, &tbl, &mut w1);
    assert_eq!(
        s1.comparisons_folded, 0,
        "mutated by-value ConstTree::Aggregate must not fold `arr[idx] == 0`"
    );

    // 2. Positive: unmutated by-value `ConstTree::Aggregate` still proves `[126, 126]` and folds.
    let mut unmutated = build_case(false);
    let mut w2 = WitnessBatch::new();
    let s2 = run(&mut unmutated, &tbl, &mut w2);
    assert_eq!(
        s2.comparisons_folded, 1,
        "unmutated by-value ConstTree::Aggregate should still prove `[126, 126]`"
    );
    w2.check(&unmutated, &tbl).expect("witness checks");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests unsigned/signed relational facts and direct subtraction switches inline"
)]
fn relational_facts_and_sub_refinement_fold_split_at_and_split_first_guards() {
    let mut interns = Interns::new();
    let agg_raw_ptr = interns.intern_str("aggregate_raw_ptr");
    let unchecked_sub = interns.intern_str("unchecked_sub");
    let mut tbl = table();
    const BOOL: TypeId = TypeId(40);
    const I32: TypeId = TypeId(41);
    const RAW_U8: TypeId = TypeId(42);
    const RAW_SLICE: TypeId = TypeId(43);
    let sized = LayoutFacts::unknown(true);
    let mk_js = |int: Option<IntFacts>, peeled: TypeId, pf: Option<PointerForm>| JsFacts {
        shape: match (int, pf) {
            (Some(i), _) => JsShape::Int(i),
            (None, Some(p)) => JsShape::Pointer(p),
            (None, None) => JsShape::Plain,
        },
        ..JsFacts::plain(peeled)
    };
    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: mk_js(None, BOOL, None),
    });
    tbl.insert(TypeDescriptor {
        id: I32,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: sized,
        js: mk_js(
            Some(IntFacts {
                signed: true,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            I32,
            None,
        ),
    });
    tbl.insert(TypeDescriptor {
        id: RAW_U8,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: U8,
            mutable: false,
        },
        layout: sized,
        js: mk_js(None, RAW_U8, Some(PointerForm::Slot)),
    });
    tbl.insert(TypeDescriptor {
        id: RAW_SLICE,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: SLICE,
            mutable: false,
        },
        layout: sized,
        js: mk_js(None, RAW_SLICE, Some(PointerForm::FatSlice)),
    });

    // 1. Positive unsigned: under `i < len`, both `i <= len` (`split_at`) and
    //    `PtrMetadata(&*aggregate_raw_ptr(ptr, unchecked_sub(len, i))) >= 1` (`split_first`)
    //    and `Switch(rem, 0 => empty, default => nonempty)` fold cleanly.
    let build_unsigned = |guard_op: BinaryOp| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 901,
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
                arguments: vec![REF_SLICE, U32],
                result: U32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let slice = b.param(REF_SLICE, NO_ORIGIN);
        let idx = b.param(U32, NO_ORIGIN);
        let len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE,
            },
            U32,
            NO_ORIGIN,
        );
        let guard = b.op(
            entry,
            OpKind::Binary {
                op: guard_op,
                l: idx,
                r: len,
                ty: U32,
            },
            BOOL,
            NO_ORIGIN,
        );
        let in_bb = b.block();
        let exit_bb = b.block();
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: guard,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit_bb)],
                default: BlockTarget::bare(in_bb),
            },
        );
        let le_check = b.op(
            in_bb,
            OpKind::Binary {
                op: BinaryOp::Le,
                l: idx,
                r: len,
                ty: U32,
            },
            BOOL,
            NO_ORIGIN,
        );
        let split_bb = b.block();
        let panic_bb = b.block();
        b.terminate(
            in_bb,
            RTerm::Switch {
                scrut: le_check,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, panic_bb)],
                default: BlockTarget::bare(split_bb),
            },
        );
        let raw_ptr = b.op(
            split_bb,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: slice,
                from: REF_SLICE,
                to: RAW_U8,
            },
            RAW_U8,
            NO_ORIGIN,
        );
        let rem = b.op(
            split_bb,
            OpKind::Intrinsic {
                name: unchecked_sub,
                args: vec![len, idx],
                types: vec![U32],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            U32,
            NO_ORIGIN,
        );
        let rest_raw = b.op(
            split_bb,
            OpKind::Intrinsic {
                name: agg_raw_ptr,
                args: vec![raw_ptr, rem],
                types: vec![RAW_SLICE],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            RAW_SLICE,
            NO_ORIGIN,
        );
        let rest_ref = b.op(
            split_bb,
            OpKind::BorrowView {
                root: Root::Value(rest_raw),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_SLICE,
            NO_ORIGIN,
        );
        let rest_len = b.op(
            split_bb,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: rest_ref,
                ty: REF_SLICE,
            },
            U32,
            NO_ORIGIN,
        );
        let one = b.op(
            split_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        let has_first = b.op(
            split_bb,
            OpKind::Binary {
                op: BinaryOp::Ge,
                l: rest_len,
                r: one,
                ty: U32,
            },
            BOOL,
            NO_ORIGIN,
        );
        let ok_bb = b.block();
        b.terminate(
            split_bb,
            RTerm::Switch {
                scrut: has_first,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, panic_bb)],
                default: BlockTarget::bare(ok_bb),
            },
        );
        let nonempty_bb = b.block();
        b.terminate(
            ok_bb,
            RTerm::Switch {
                scrut: rest_len,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, panic_bb)],
                default: BlockTarget::bare(nonempty_bb),
            },
        );
        b.terminate(nonempty_bb, RTerm::Return(Some(rest_len)));
        b.terminate(panic_bb, RTerm::Unreachable);
        let zero = b.op(
            exit_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        b.terminate(exit_bb, RTerm::Return(Some(zero)));
        (finished(b), in_bb, split_bb, ok_bb, nonempty_bb)
    };

    let (mut func_lt, in_bb, split_bb, ok_bb, nonempty_bb) = build_unsigned(BinaryOp::Lt);
    let mut w_lt = WitnessBatch::new();
    let s_lt =
        run_with_interns_facts_and_effects(&mut func_lt, &tbl, &interns, None, None, &mut w_lt);
    assert_eq!(
        s_lt.comparisons_folded, 3,
        "expected i<=len, rem>=1, and Switch(rem,0) to fold (plus both bool switches)"
    );
    assert!(matches!(func_lt.blocks[in_bb].term, RTerm::Goto(ref t) if t.block == split_bb));
    assert!(matches!(func_lt.blocks[split_bb].term, RTerm::Goto(ref t) if t.block == ok_bb));
    assert!(matches!(func_lt.blocks[ok_bb].term, RTerm::Goto(ref t) if t.block == nonempty_bb));
    func_lt.verify(&tbl).expect("folded unsigned func verifies");
    w_lt.check(&func_lt, &tbl).expect("witness checks");

    // 2. Negative: under `i <= len`, `i <= len` folds, but `rem = len - i` can be `0`, so
    //    `rest_len >= 1` MUST NOT fold (and `ok_le` is inside `rest_len >= 1` so its `Switch`
    //    folds legitimately from the `>= 1` edge!).
    let (mut func_le, in_le, split_le, ok_le, nonempty_le) = build_unsigned(BinaryOp::Le);
    let mut w_le = WitnessBatch::new();
    let _s_le =
        run_with_interns_facts_and_effects(&mut func_le, &tbl, &interns, None, None, &mut w_le);
    assert!(matches!(func_le.blocks[in_le].term, RTerm::Goto(ref t) if t.block == split_le));
    assert!(
        matches!(func_le.blocks[split_le].term, RTerm::Switch { .. }),
        "rem >= 1 must NOT fold when only i <= len holds"
    );
    assert!(matches!(func_le.blocks[ok_le].term, RTerm::Goto(ref t) if t.block == nonempty_le));
    w_le.check(&func_le, &tbl).expect("negative witness checks");

    // 2b. Direct `Switch(rem, 0)` without a dominating `rem >= 1` guard: folds under `i < len`,
    //     MUST NOT fold under `i <= len`.
    let build_direct_switch = |guard_op: BinaryOp| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 903,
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
                arguments: vec![REF_SLICE, U32],
                result: U32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let slice = b.param(REF_SLICE, NO_ORIGIN);
        let idx = b.param(U32, NO_ORIGIN);
        let len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE,
            },
            U32,
            NO_ORIGIN,
        );
        let guard = b.op(
            entry,
            OpKind::Binary {
                op: guard_op,
                l: idx,
                r: len,
                ty: U32,
            },
            BOOL,
            NO_ORIGIN,
        );
        let in_bb = b.block();
        let exit_bb = b.block();
        let nonempty_bb = b.block();
        let panic_bb = b.block();
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: guard,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit_bb)],
                default: BlockTarget::bare(in_bb),
            },
        );
        let rem = b.op(
            in_bb,
            OpKind::Intrinsic {
                name: unchecked_sub,
                args: vec![len, idx],
                types: vec![U32],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(
            in_bb,
            RTerm::Switch {
                scrut: rem,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, panic_bb)],
                default: BlockTarget::bare(nonempty_bb),
            },
        );
        b.terminate(nonempty_bb, RTerm::Return(Some(rem)));
        b.terminate(panic_bb, RTerm::Unreachable);
        let zero = b.op(
            exit_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        b.terminate(exit_bb, RTerm::Return(Some(zero)));
        (finished(b), in_bb, nonempty_bb)
    };
    let (mut sw_lt, sw_in_lt, sw_nonempty_lt) = build_direct_switch(BinaryOp::Lt);
    let mut w_sw_lt = WitnessBatch::new();
    let s_sw_lt =
        run_with_interns_facts_and_effects(&mut sw_lt, &tbl, &interns, None, None, &mut w_sw_lt);
    assert_eq!(s_sw_lt.comparisons_folded, 1);
    assert!(matches!(sw_lt.blocks[sw_in_lt].term, RTerm::Goto(ref t) if t.block == sw_nonempty_lt));
    w_sw_lt
        .check(&sw_lt, &tbl)
        .expect("direct switch lt witness");

    let (mut sw_le, sw_in_le, _) = build_direct_switch(BinaryOp::Le);
    let mut w_sw_le = WitnessBatch::new();
    let s_sw_le =
        run_with_interns_facts_and_effects(&mut sw_le, &tbl, &interns, None, None, &mut w_sw_le);
    assert_eq!(s_sw_le.comparisons_folded, 0);
    assert!(
        matches!(sw_le.blocks[sw_in_le].term, RTerm::Switch { .. }),
        "direct Switch(rem, 0) must NOT fold when only i <= len holds"
    );

    // 3. Signed relational implication: under `a < b` (i32), `a <= b` folds to `true`, while
    //    under `a <= b`, `a < b` must NOT fold.
    let build_signed = |guard_op: BinaryOp, inner_op: BinaryOp| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 902,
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
                arguments: vec![I32, I32],
                result: BOOL,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let a = b.param(I32, NO_ORIGIN);
        let rhs = b.param(I32, NO_ORIGIN);
        let guard = b.op(
            entry,
            OpKind::Binary {
                op: guard_op,
                l: a,
                r: rhs,
                ty: I32,
            },
            BOOL,
            NO_ORIGIN,
        );
        let in_bb = b.block();
        let exit_bb = b.block();
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: guard,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit_bb)],
                default: BlockTarget::bare(in_bb),
            },
        );
        let inner = b.op(
            in_bb,
            OpKind::Binary {
                op: inner_op,
                l: a,
                r: rhs,
                ty: I32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(in_bb, RTerm::Return(Some(inner)));
        let f = b.op(
            exit_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(exit_bb, RTerm::Return(Some(f)));
        finished(b)
    };
    let mut s_pos = build_signed(BinaryOp::Lt, BinaryOp::Le);
    let mut ws = WitnessBatch::new();
    let stats_pos = run(&mut s_pos, &tbl, &mut ws);
    assert_eq!(stats_pos.comparisons_folded, 1);
    ws.check(&s_pos, &tbl).expect("signed positive witness");

    let mut s_neg = build_signed(BinaryOp::Le, BinaryOp::Lt);
    let mut wn = WitnessBatch::new();
    let stats_neg = run(&mut s_neg, &tbl, &mut wn);
    assert_eq!(
        stats_neg.comparisons_folded, 0,
        "a <= b must not imply a < b"
    );
}

#[test]
fn smi_intervals_bounds_unit_stepped_zero_eq_loop_and_rejects_step_two() {
    let mut tbl = table();
    const BOOL: TypeId = TypeId(99);
    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: JsFacts::plain(BOOL),
    });
    let interns = Interns::new();
    let build = |step: u128| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 920,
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
                result: U32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let sl = b.param(REF_SLICE, NO_ORIGIN);
        let len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: sl,
                ty: REF_SLICE,
            },
            U32,
            NO_ORIGIN,
        );
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let i = b.block_param(header, U32, NO_ORIGIN);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![zero])));

        let eq = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: i,
                r: len,
                ty: U32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: eq,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(exit),
                }],
                default: BlockTarget::bare(body),
            },
        );
        let k = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: step,
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: k,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
        b.terminate(exit, RTerm::Return(Some(i)));
        (finished(b), i, next)
    };

    let (f1, i1, next1) = build(1);
    let smi1 = nonneg_i31_u32_values(&f1, &tbl, &interns, None);
    assert!(
        smi1.contains(&i1) && smi1.contains(&next1),
        "0..len unit-stepped Eq/Ne loop must prove i and i+1 <= i32::MAX: {smi1:?}"
    );

    let (f2, _i2, next2) = build(2);
    let smi2 = nonneg_i31_u32_values(&f2, &tbl, &interns, None);
    assert!(
        !smi2.contains(&next2),
        "step-2 Eq/Ne loop can skip past len and wrap, so i+2 must NOT be proven <= i32::MAX"
    );
}

#[test]
fn precise_effect_between_allows_same_ssa_scalar_across_effectful_call_and_blocks_reread() {
    let tbl = table();

    // Positive: dominating guard `idx < len` and assert `idx < len` share the exact same
    // immutable SSA register `len` across an effectful call -> assert elides with valid witness.
    let mut b_same = builder();
    let entry = FuncBuilder::ENTRY;
    let slice = b_same.param(REF_SLICE, NO_ORIGIN);
    let idx = b_same.param(U32, NO_ORIGIN);
    let len = metadata(&mut b_same, entry, slice);
    let guard = compare(&mut b_same, entry, BinaryOp::Lt, idx, len);
    let body = b_same.block();
    let exit = b_same.block();
    b_same.terminate(
        entry,
        RTerm::Switch {
            scrut: guard,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(body),
        },
    );
    effect_call(&mut b_same, body);
    bounds_assert(&mut b_same, body, idx, len);
    b_same.terminate(body, RTerm::Return(Some(idx)));
    b_same.terminate(exit, RTerm::Return(Some(len)));
    let mut f_same = finished(b_same);
    let mut w_same = WitnessBatch::new();
    let stats_same = run(&mut f_same, &tbl, &mut w_same);
    assert_eq!(stats_same.asserts_removed, 1);
    assert_eq!(asserts(&f_same), 0);
    w_same
        .check(&f_same, &tbl)
        .expect("same-SSA scalar witness verifies");

    // Negative: distinct `PtrMetadata(slice)` re-read across an effectful call must stay blocked!
    let mut b_reread = builder();
    let entry = FuncBuilder::ENTRY;
    let slice = b_reread.param(REF_SLICE, NO_ORIGIN);
    let idx = b_reread.param(U32, NO_ORIGIN);
    let len1 = metadata(&mut b_reread, entry, slice);
    let guard = compare(&mut b_reread, entry, BinaryOp::Lt, idx, len1);
    let body = b_reread.block();
    let exit = b_reread.block();
    b_reread.terminate(
        entry,
        RTerm::Switch {
            scrut: guard,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(body),
        },
    );
    effect_call(&mut b_reread, body);
    let len2 = metadata(&mut b_reread, body, slice);
    bounds_assert(&mut b_reread, body, idx, len2);
    b_reread.terminate(body, RTerm::Return(Some(idx)));
    b_reread.terminate(exit, RTerm::Return(Some(len1)));
    let mut f_reread = finished(b_reread);
    let mut w_reread = WitnessBatch::new();
    let stats_reread = run(&mut f_reread, &tbl, &mut w_reread);
    assert_eq!(
        stats_reread.asserts_removed, 0,
        "distinct PtrMetadata re-read across effectful call must NOT be elided"
    );
    assert_eq!(asserts(&f_reread), 1);
}

#[test]
fn static_lut_512_cap_bounds_259_element_array() {
    let mut tbl = table();
    const ARR_259_U8: TypeId = TypeId(120);
    const REF_ARR_259_U8: TypeId = TypeId(121);
    const REF_U8: TypeId = TypeId(122);
    let sized = LayoutFacts::unknown(true);
    let mk_js = |peeled: TypeId| JsFacts::plain(peeled);
    tbl.insert(TypeDescriptor {
        id: ARR_259_U8,
        name: None,
        kind: TypeKind::Array {
            element: U8,
            length: 259,
        },
        layout: LayoutFacts::sized(259, std::num::NonZeroU64::MIN),
        js: mk_js(ARR_259_U8),
    });
    tbl.insert(TypeDescriptor {
        id: REF_ARR_259_U8,
        name: None,
        kind: TypeKind::Reference {
            pointee: ARR_259_U8,
            mutable: false,
        },
        layout: sized,
        js: mk_js(REF_ARR_259_U8),
    });
    tbl.insert(TypeDescriptor {
        id: REF_U8,
        name: None,
        kind: TypeKind::Reference {
            pointee: U8,
            mutable: false,
        },
        layout: sized,
        js: mk_js(REF_U8),
    });

    let items: Vec<ConstTree> = (0u128..259)
        .map(|i| ConstTree::Scalar {
            bits: i % 16,
            width: IntWidth::W8,
        })
        .collect();
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let idx = b.param(U32, NO_ORIGIN);
    let lut = b.op(
        entry,
        OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Aggregate(items)))),
        REF_ARR_259_U8,
        NO_ORIGIN,
    );
    let elem_ptr = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(lut),
            path: vec![Proj::Deref, Proj::Index(idx)],
            mutable: false,
        },
        REF_U8,
        NO_ORIGIN,
    );
    let elem = b.op(entry, OpKind::Deref(elem_ptr), U8, NO_ORIGIN);
    let elem_u32 = b.op(
        entry,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: elem,
            from: U8,
            to: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let lim = constant(&mut b, entry, 16);
    bounds_assert(&mut b, entry, elem_u32, lim);
    b.terminate(entry, RTerm::Return(Some(elem_u32)));

    let mut func = finished(b);
    let mut ws = WitnessBatch::new();
    let stats = run(&mut func, &tbl, &mut ws);
    assert_eq!(
        stats.asserts_removed, 1,
        "259-element inline LUT must be bounded by the 512 cap"
    );
    ws.check(&func, &tbl).expect("LUT bounds witness verifies");
}

#[test]
fn chain_add_sub_monotone_proves_and_rejects_unbounded_wrap() {
    let tbl = table();

    // Positive: `pos < len` (so `pos <= isize::MAX`, no wrap on `pos + 2`), `dist <= pos`,
    // `pos + 2 < len` -> proves `(pos - dist) + 2 < len` via `ChainStep::AddSubMonotone`.
    let build = |guard_pos_lt_len: bool| {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let sl = b.param(REF_SLICE, NO_ORIGIN);
        let pos = b.param(U32, NO_ORIGIN);
        let dist = b.param(U32, NO_ORIGIN);
        let len = metadata(&mut b, entry, sl);
        let c2 = constant(&mut b, entry, 2);

        let b1 = b.block();
        let b2 = b.block();
        let b3 = b.block();
        let exit = b.block();

        if guard_pos_lt_len {
            let g0 = compare(&mut b, entry, BinaryOp::Lt, pos, len);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: g0,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(b1),
                },
            );
        } else {
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(b1)));
        }

        let g1 = compare(&mut b, b1, BinaryOp::Le, dist, pos);
        b.terminate(
            b1,
            RTerm::Switch {
                scrut: g1,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(b2),
            },
        );

        let pos_p2 = b.op(
            b2,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: pos,
                r: c2,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let g2 = compare(&mut b, b2, BinaryOp::Lt, pos_p2, len);
        b.terminate(
            b2,
            RTerm::Switch {
                scrut: g2,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(b3),
            },
        );

        let sub = b.op(
            b3,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: pos,
                r: dist,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let idx = b.op(
            b3,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: sub,
                r: c2,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        bounds_assert(&mut b, b3, idx, len);
        b.terminate(b3, RTerm::Return(Some(idx)));
        b.terminate(exit, RTerm::Return(Some(len)));
        finished(b)
    };

    let mut f_ok = build(true);
    let mut w_ok = WitnessBatch::new();
    let stats_ok = run(&mut f_ok, &tbl, &mut w_ok);
    assert_eq!(stats_ok.asserts_removed, 1);
    assert!(
        w_ok.anchored.iter().any(|w| matches!(
            w,
            AnchoredWitness::BoundsRemoved {
                fact: BoundsFact::Chain(steps),
                ..
            } if steps.iter().any(|s| matches!(s, ChainStep::AddSubMonotone { offset: 2, .. }))
        )),
        "expected AddSubMonotone chain witness, got {w_ok:?}"
    );
    w_ok.check(&f_ok, &tbl)
        .expect("AddSubMonotone witness must verify");

    // Corrupted witness (wrong offset) must be rejected.
    let mut w_bad = w_ok.clone();
    if let AnchoredWitness::BoundsRemoved {
        fact: BoundsFact::Chain(steps),
        ..
    } = &mut w_bad.anchored[0]
    {
        if let ChainStep::AddSubMonotone { offset, .. } = &mut steps[0] {
            *offset = 3;
        }
    }
    assert!(w_bad.check(&f_ok, &tbl).is_err());

    // Negative: without `pos < len` bounding `pos <= u32::MAX - 2`, `pos + 2` could wrap!
    let mut f_wrap = build(false);
    let mut w_wrap = WitnessBatch::new();
    let stats_wrap = run(&mut f_wrap, &tbl, &mut w_wrap);
    assert_eq!(
        stats_wrap.asserts_removed, 0,
        "unbounded pos + 2 may wrap and must NOT be proved via AddSubMonotone"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests 16..64 upward loop, downward stepped_sub loop, and max-update Round-0 infeasibility"
)]
fn loop_16_to_64_and_downward_loop_and_max_update_preserve_lower_bounds() {
    let mut tbl = table();
    const BOOL: TypeId = TypeId(130);
    const OVF_PAIR: TypeId = TypeId(131);
    let sized = LayoutFacts::unknown(true);
    let mk_js = |peeled: TypeId| JsFacts::plain(peeled);
    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: sized,
        js: mk_js(BOOL),
    });
    tbl.insert(TypeDescriptor {
        id: OVF_PAIR,
        name: None,
        kind: TypeKind::Tuple(vec![U32, BOOL]),
        layout: sized,
        js: mk_js(OVF_PAIR),
    });
    let interns = Interns::new();

    // 1. `for j in 16..64` using `Field(0)` of `AddWithOverflow` preserves `lo == 16`, so
    //    `j - 16` is in `[0, 47]` and `j - 16 < 48` folds to `true` + is `SmiI31`.
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let c16 = constant(&mut b, entry, 16);
        let c64 = constant(&mut b, entry, 64);
        let c1 = constant(&mut b, entry, 1);
        let c48 = constant(&mut b, entry, 48);
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let j = b.block_param(header, U32, NO_ORIGIN);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![c16])));
        let lt = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: j,
                r: c64,
                ty: U32,
            },
            BOOL,
            NO_ORIGIN,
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
        let sub = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: j,
                r: c16,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        bounds_assert(&mut b, body, sub, c48);
        let ovf = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::AddWithOverflow,
                l: j,
                r: c1,
                ty: U32,
            },
            OVF_PAIR,
            NO_ORIGIN,
        );
        let next = b.op(
            body,
            OpKind::Field {
                base: ovf,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
        b.terminate(exit, RTerm::Return(Some(j)));

        let mut func = finished(b);
        let smi = nonneg_i31_u32_values(&func, &tbl, &interns, None);
        assert!(
            smi.contains(&sub),
            "j - 16 in 16..64 loop must preserve lo == 16 and be SmiI31"
        );
        let mut ws = WitnessBatch::new();
        let stats = run(&mut func, &tbl, &mut ws);
        assert_eq!(stats.asserts_removed, 1);
        ws.check(&func, &tbl).expect("16..64 witness verifies");
    }

    // 2. Downward loop `nl = 286; while nl > 2 { nl -= 1 }` preserves `nl.lo() == 2` via `stepped_sub`.
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let c286 = constant(&mut b, entry, 286);
        let c2 = constant(&mut b, entry, 2);
        let c1 = constant(&mut b, entry, 1);
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let nl = b.block_param(header, U32, NO_ORIGIN);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![c286])));
        let gt = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Gt,
                l: nl,
                r: c2,
                ty: U32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: gt,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: nl,
                r: c1,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
        let diff = b.op(
            exit,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: nl,
                r: c2,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(exit, RTerm::Return(Some(diff)));
        let func = finished(b);
        let smi = nonneg_i31_u32_values(&func, &tbl, &interns, None);
        assert!(
            smi.contains(&diff),
            "downward loop `while nl > 2 {{ nl -= 1 }}` must preserve nl >= 2 so nl - 2 is SmiI31"
        );
    }

    // 3. Max-update `nl = 2; for i in 0..286 { if i > nl { nl = i } }` preserves `nl.lo() == 2`
    //    because Round-0 infeasibility ignores the unreachable `then` edge when `i = [0, 0]`.
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let c0 = constant(&mut b, entry, 0);
        let c2 = constant(&mut b, entry, 2);
        let c1 = constant(&mut b, entry, 1);
        let c286 = constant(&mut b, entry, 286);
        let header = b.block();
        let body = b.block();
        let then_b = b.block();
        let else_b = b.block();
        let latch = b.block();
        let exit = b.block();
        let i = b.block_param(header, U32, NO_ORIGIN);
        let nl = b.block_param(header, U32, NO_ORIGIN);
        let nl_next = b.block_param(latch, U32, NO_ORIGIN);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![c0, c2])));
        let lt = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: c286,
                ty: U32,
            },
            BOOL,
            NO_ORIGIN,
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
        let gt = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Gt,
                l: i,
                r: nl,
                ty: U32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            body,
            RTerm::Switch {
                scrut: gt,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, else_b)],
                default: BlockTarget::bare(then_b),
            },
        );
        b.terminate(then_b, RTerm::Goto(BlockTarget::new(latch, vec![i])));
        b.terminate(else_b, RTerm::Goto(BlockTarget::new(latch, vec![nl])));
        let i_next = b.op(
            latch,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: c1,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(
            latch,
            RTerm::Goto(BlockTarget::new(header, vec![i_next, nl_next])),
        );
        let diff = b.op(
            exit,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: nl,
                r: c2,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(exit, RTerm::Return(Some(diff)));
        let func = finished(b);
        let smi = nonneg_i31_u32_values(&func, &tbl, &interns, None);
        assert!(
            smi.contains(&diff),
            "`if i > nl {{ nl = i }}` must preserve nl >= 2 so nl - 2 is SmiI31"
        );
    }
}

#[test]
fn signed_to_unsigned_int_to_int_bridge_proves_smi_i31_and_rejects_negative() {
    let mut tbl = table();
    const I32: TypeId = TypeId(140);
    const BOOL: TypeId = TypeId(141);
    let sized = LayoutFacts::unknown(true);
    let mut i32_js = JsFacts {
        shape: JsShape::Int(IntFacts {
            signed: true,
            width: IntWidth::W32,
        }),
        ..JsFacts::plain(I32)
    };
    tbl.insert(TypeDescriptor {
        id: I32,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: sized,
        js: i32_js.clone(),
    });
    i32_js.shape = JsShape::Plain;
    i32_js.peeled = BOOL;
    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: sized,
        js: i32_js,
    });
    let interns = Interns::new();

    // Positive: `if s >= 0 { let u = s as u32; }` -> `u` is in `[0, i32::MAX]` (`SmiI31`).
    let mut b_pos = builder();
    let entry = FuncBuilder::ENTRY;
    let s = b_pos.param(I32, NO_ORIGIN);
    let z_i32 = b_pos.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    let ge = b_pos.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Ge,
            l: s,
            r: z_i32,
            ty: I32,
        },
        BOOL,
        NO_ORIGIN,
    );
    let pos_blk = b_pos.block();
    let neg_blk = b_pos.block();
    b_pos.terminate(
        entry,
        RTerm::Switch {
            scrut: ge,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, neg_blk)],
            default: BlockTarget::bare(pos_blk),
        },
    );
    let u_pos = b_pos.op(
        pos_blk,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: s,
            from: I32,
            to: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b_pos.terminate(pos_blk, RTerm::Return(Some(u_pos)));
    let u_neg = b_pos.op(
        neg_blk,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: s,
            from: I32,
            to: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b_pos.terminate(neg_blk, RTerm::Return(Some(u_neg)));
    let func = finished(b_pos);
    let smi = nonneg_i31_u32_values(&func, &tbl, &interns, None);
    assert!(
        smi.contains(&u_pos),
        "non-negative i32 -> u32 cast must be SmiI31"
    );
    assert!(
        !smi.contains(&u_neg),
        "negative i32 -> u32 cast must NOT be SmiI31"
    );
}

#[test]
fn post_push_vec_len_ge_1_and_vec_from_elem_with_drop() {
    use crate::jir::semantic::DropGlue;

    let mut tbl = table();
    const VEC_U8: TypeId = TypeId(150);
    const MUT_REF_VEC_U8: TypeId = TypeId(151);
    const REF_VEC_U8: TypeId = TypeId(152);
    let sized = LayoutFacts::unknown(true);
    let mk_js = |peeled: TypeId, is_indirect: bool| JsFacts {
        is_indirect,
        ..JsFacts::plain(peeled)
    };
    tbl.insert(TypeDescriptor {
        id: VEC_U8,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 150,
            },
            args: vec![U8],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..Default::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js(VEC_U8, true),
    });
    tbl.insert(TypeDescriptor {
        id: MUT_REF_VEC_U8,
        name: None,
        kind: TypeKind::Reference {
            pointee: VEC_U8,
            mutable: true,
        },
        layout: sized,
        js: mk_js(MUT_REF_VEC_U8, false),
    });
    tbl.insert(TypeDescriptor {
        id: REF_VEC_U8,
        name: None,
        kind: TypeKind::Reference {
            pointee: VEC_U8,
            mutable: false,
        },
        layout: sized,
        js: mk_js(REF_VEC_U8, false),
    });
    let interns = Interns::new();

    // 1. Post-push `v.len() >= 1` makes `v.len() - 1` SmiI31!
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let v_ref = b.param(MUT_REF_VEC_U8, NO_ORIGIN);
        let x = b.param(U8, NO_ORIGIN);
        let c1 = constant(&mut b, entry, 1);
        b.effect(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 151,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![v_ref, x],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            NO_ORIGIN,
        );
        let n = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 152,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![v_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            U32,
            NO_ORIGIN,
        );
        let last = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: n,
                r: c1,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(Some(last)));
        let func = finished(b);
        let smi = nonneg_i31_u32_values(&func, &tbl, &interns, None);
        assert!(
            smi.contains(&last),
            "post-push `v.len() - 1` must be non-underflowing SmiI31"
        );
    }

    // 2. SSA `VecFromElem(0, m)` with whole-Vec `DropGlue::Direct` still unifies `best.len() == m`!
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let m = b.param(U32, NO_ORIGIN);
        let idx = b.param(U32, NO_ORIGIN);
        let z = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            U8,
            NO_ORIGIN,
        );
        let best = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 153,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![z, m],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecFromElem),
            },
            VEC_U8,
            NO_ORIGIN,
        );
        let guard = compare(&mut b, entry, BinaryOp::Lt, idx, m);
        let body = b.block();
        let exit = b.block();
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: guard,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let best_ref = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(best),
                path: Vec::new(),
                mutable: false,
            },
            REF_VEC_U8,
            NO_ORIGIN,
        );
        let sl = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 154,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![best_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            REF_SLICE,
            NO_ORIGIN,
        );
        let sl_len = metadata(&mut b, body, sl);
        bounds_assert(&mut b, body, idx, sl_len);
        b.effect(
            body,
            OpKind::Drop {
                root: Root::Value(best),
                path: Vec::new(),
                glue: DropGlue::Direct(mires_object::jir::semantic::DirectItemRef {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 155,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                }),
            },
            NO_ORIGIN,
        );
        b.terminate(body, RTerm::Return(Some(idx)));
        b.terminate(exit, RTerm::Return(Some(m)));
        let mut func = finished(b);
        let mut ws = WitnessBatch::new();
        let stats = run(&mut func, &tbl, &mut ws);
        assert_eq!(
            stats.asserts_removed, 1,
            "SSA VecFromElem with whole-Vec Drop must unify length with m"
        );
        ws.check(&func, &tbl)
            .expect("SSA VecFromElem witness must verify");
    }
}

#[test]
fn single_predecessor_min_diamond_proves_chain_with_witness() {
    let mut tbl = table();
    const BOOL: TypeId = TypeId(160);
    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::unknown(true),
        js: JsFacts::plain(BOOL),
    });

    // Single predecessor `entry` branches on `a < len` and passes `(len, a)` directly to `merge(m)`.
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let sl = b.param(REF_SLICE, NO_ORIGIN);
    let a = b.param(U32, NO_ORIGIN);
    let i = b.param(U32, NO_ORIGIN);
    let len = metadata(&mut b, entry, sl);
    let lt = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: a,
            r: len,
            ty: U32,
        },
        BOOL,
        NO_ORIGIN,
    );
    let merge = b.block();
    let body = b.block();
    let exit = b.block();
    let m = b.block_param(merge, U32, NO_ORIGIN);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: lt,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::new(0, BlockTarget::new(merge, vec![len]))],
            default: BlockTarget::new(merge, vec![a]),
        },
    );
    let i_lt_m = b.op(
        merge,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: i,
            r: m,
            ty: U32,
        },
        BOOL,
        NO_ORIGIN,
    );
    b.terminate(
        merge,
        RTerm::Switch {
            scrut: i_lt_m,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(body),
        },
    );
    bounds_assert(&mut b, body, i, len);
    b.terminate(body, RTerm::Return(Some(i)));
    b.terminate(exit, RTerm::Return(Some(m)));

    let mut func = finished(b);
    let mut ws = WitnessBatch::new();
    let stats = run(&mut func, &tbl, &mut ws);
    assert_eq!(
        stats.asserts_removed, 1,
        "single-predecessor min(a, len) diamond must prove i < m <= len"
    );
    assert!(
        ws.anchored.iter().any(|w| matches!(
            w,
            AnchoredWitness::BoundsRemoved {
                fact: BoundsFact::Chain(steps),
                ..
            } if steps.iter().any(|s| matches!(s, ChainStep::MinParam { .. }))
        )),
        "expected MinParam chain witness, got {ws:?}"
    );
    ws.check(&func, &tbl)
        .expect("single-predecessor MinParam witness must verify");
}

#[test]
fn native_map_with_capacity_range_check_elision_and_witness() {
    use crate::jir::repr::{
        NativeMapKind, NativeMapMeta, NativeMapOp, NativeMapStorage, Tier1KeyKind, Tier1Layout,
        Tier1ValKind, TypedArrayKind,
    };

    let tbl = table();
    let mk_meta = |kind: NativeMapKind| NativeMapMeta {
        map_ty: U32,
        key_ty: U32,
        storage: match kind {
            NativeMapKind::JsMap => NativeMapStorage::JsMap {
                val_ty: U32,
                unboxed_values: true,
                preserve_key: false,
                is_btree_str: false,
            },
            NativeMapKind::JsSet => NativeMapStorage::JsSet,
            NativeMapKind::Tier1Map => NativeMapStorage::Tier1Map {
                val_ty: U32,
                layout: Tier1Layout {
                    key: Tier1KeyKind::U32,
                    val: Tier1ValKind::Typed(TypedArrayKind::U32),
                    key_is_bool: false,
                },
            },
            NativeMapKind::Tier1Set => NativeMapStorage::Tier1Set {
                key: Tier1KeyKind::U32,
                key_is_bool: false,
            },
        },
        checks_hash_capacity: true,
    };

    // Positive 1: JsMap with `cap <= 1024` clears `checks_hash_capacity` AND rewrites to `New`.
    let build = |kind: NativeMapKind, guarded: bool| {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let cap = b.param(U32, NO_ORIGIN);
        let lim = constant(&mut b, entry, 1024);
        let work = b.block();
        let exit = b.block();
        if guarded {
            let le = compare(&mut b, entry, BinaryOp::Le, cap, lim);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: le,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(work),
                },
            );
        } else {
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(work)));
        }
        let m = b.op(
            work,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: mk_meta(kind),
                action: NativeMapAction::WithCapacity { cap },
            })),
            U32,
            NO_ORIGIN,
        );
        b.terminate(work, RTerm::Return(Some(m)));
        b.terminate(exit, RTerm::Return(Some(cap)));
        (finished(b), work, cap)
    };

    let (mut f_js, work_js, _) = build(NativeMapKind::JsMap, true);
    let mut w_js = WitnessBatch::new();
    let stats_js = run(&mut f_js, &tbl, &mut w_js);
    assert_eq!(stats_js.comparisons_folded, 1);
    match &f_js.blocks[work_js].plain_ops[0].kind {
        OpKind::NativeMap(m) => {
            assert!(!m.meta.checks_hash_capacity);
            assert_eq!(m.action, NativeMapAction::New);
        }
        other => panic!("expected NativeMap, got {other:?}"),
    }
    w_js.check(&f_js, &tbl)
        .expect("JsMap HashCapacityCheckElided witness must verify");

    // Positive 2: Tier1Map clears `checks_hash_capacity` while preserving `WithCapacity { cap }`.
    let (mut f_t1, work_t1, cap_t1) = build(NativeMapKind::Tier1Map, true);
    let mut w_t1 = WitnessBatch::new();
    let stats_t1 = run(&mut f_t1, &tbl, &mut w_t1);
    assert_eq!(stats_t1.comparisons_folded, 1);
    match &f_t1.blocks[work_t1].plain_ops[0].kind {
        OpKind::NativeMap(m) => {
            assert!(!m.meta.checks_hash_capacity);
            assert_eq!(m.action, NativeMapAction::WithCapacity { cap: cap_t1 });
        }
        other => panic!("expected NativeMap, got {other:?}"),
    }
    w_t1.check(&f_t1, &tbl)
        .expect("Tier1Map HashCapacityCheckElided witness must verify");

    // Negative 1: unconstrained `u32` capacity must keep `checks_hash_capacity == true`.
    let (mut f_unb, work_unb, cap_unb) = build(NativeMapKind::JsMap, false);
    let mut w_unb = WitnessBatch::new();
    let stats_unb = run(&mut f_unb, &tbl, &mut w_unb);
    assert_eq!(stats_unb.comparisons_folded, 0);
    match &f_unb.blocks[work_unb].plain_ops[0].kind {
        OpKind::NativeMap(m) => assert!(m.meta.checks_hash_capacity),
        other => panic!("expected NativeMap, got {other:?}"),
    }

    // Negative 2: corrupted witness (`cap_hi > 0x2fff_ffff` or unconstrained entry param) fails.
    assert!(super::super::witness::check_anchored(
        &[AnchoredWitness::HashCapacityCheckElided {
            block: work_unb,
            cap: cap_unb,
            cap_hi: 1024,
        }],
        &f_unb,
        &tbl,
    )
    .is_err());
    assert!(super::super::witness::check_anchored(
        &[AnchoredWitness::HashCapacityCheckElided {
            block: work_js,
            cap: cap_t1,
            cap_hi: 0x3000_0000,
        }],
        &f_js,
        &tbl,
    )
    .is_err());
}

#[test]
fn bitmask_and_const_add_bounds_fixed_arrays_with_witness() {
    let mut tbl = table();
    const I32: TypeId = TypeId(150);
    const BOOL: TypeId = TypeId(151);
    const TUP_U32_BOOL: TypeId = TypeId(152);
    let sized = LayoutFacts::unknown(true);
    let mk_js = |int: Option<IntFacts>, peeled: TypeId| JsFacts {
        shape: int.map_or(JsShape::Plain, JsShape::Int),
        ..JsFacts::plain(peeled)
    };
    tbl.insert(TypeDescriptor {
        id: I32,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: sized,
        js: mk_js(
            Some(IntFacts {
                signed: true,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            I32,
        ),
    });
    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: sized,
        js: mk_js(None, BOOL),
    });
    tbl.insert(TypeDescriptor {
        id: TUP_U32_BOOL,
        name: None,
        kind: TypeKind::Tuple(vec![U32, BOOL]),
        layout: sized,
        js: mk_js(None, TUP_U32_BOOL),
    });

    // 1. `(o & 32767) < 32768`, `((s >>> 18) & 31) + 257 < 289`, and signed `(i32_x & 31) as u32 < 32`
    //    must all eliminate their bounds checks AND verify with witnesses.
    let mut b = builder();
    let e = FuncBuilder::ENTRY;
    let o = b.param(U32, NO_ORIGIN);
    let s = b.param(U32, NO_ORIGIN);
    let signed_x = b.param(I32, NO_ORIGIN);

    let m32767 = constant(&mut b, e, 32767);
    let len32768 = constant(&mut b, e, 32768);
    let masked_hash = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l: o,
            r: m32767,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    bounds_assert(&mut b, e, masked_hash, len32768);

    let c18 = constant(&mut b, e, 18);
    let shifted = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Shr,
            l: s,
            r: c18,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let m31 = constant(&mut b, e, 31);
    let masked5 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l: shifted,
            r: m31,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let c257 = constant(&mut b, e, 257);
    let add_pair = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::AddWithOverflow,
            l: masked5,
            r: c257,
            ty: U32,
        },
        TUP_U32_BOOL,
        NO_ORIGIN,
    );
    let huff_idx = b.op(
        e,
        OpKind::Field {
            base: add_pair,
            variant: None,
            field: 0,
        },
        U32,
        NO_ORIGIN,
    );
    let len289 = constant(&mut b, e, 289);
    bounds_assert(&mut b, e, huff_idx, len289);

    let signed_m31 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 31,
            width: IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    let signed_and = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l: signed_x,
            r: signed_m31,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    let cast_u32 = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: signed_and,
            from: I32,
            to: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let len32 = constant(&mut b, e, 32);
    bounds_assert(&mut b, e, cast_u32, len32);

    // Negative: signed `(signed_x & -1) as u32 < 32` can be negative -> must NOT elide!
    let signed_neg1 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: u32::MAX as u128,
            width: IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    let bad_and = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l: signed_x,
            r: signed_neg1,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    let bad_u32 = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: bad_and,
            from: I32,
            to: U32,
        },
        U32,
        NO_ORIGIN,
    );
    bounds_assert(&mut b, e, bad_u32, len32);

    b.terminate(e, RTerm::Return(Some(huff_idx)));
    let mut func = finished(b);
    let mut witnesses = WitnessBatch::new();
    let stats = run(&mut func, &tbl, &mut witnesses);
    assert_eq!(
        stats.asserts_removed, 3,
        "all 3 non-negative bitmask bounds checks must elide while negative mask stays: {stats:?}"
    );
    assert_eq!(asserts(&func), 1);
    witnesses
        .check(&func, &tbl)
        .expect("bitmask bounds witnesses must verify");
}

#[test]
fn integer_min_sum_cancel_and_sub_base_elide_with_witness() {
    let mut tbl = table();
    const BOOL: TypeId = TypeId(160);
    const TUP_U32_BOOL: TypeId = TypeId(161);
    let sized = LayoutFacts::unknown(true);
    let mk_js = |peeled: TypeId| JsFacts::plain(peeled);
    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: sized,
        js: mk_js(BOOL),
    });
    tbl.insert(TypeDescriptor {
        id: TUP_U32_BOOL,
        name: None,
        kind: TypeKind::Tuple(vec![U32, BOOL]),
        layout: sized,
        js: mk_js(TUP_U32_BOOL),
    });

    let mut interns = Interns::new();
    let int_min_sym = interns.intern_str("integer_min");

    // 1. `g = integer_min(258, r - i)` with `r <= len`, `i <= r`, `dist <= i`, `prev <= i`, `h < g`:
    //    eliminates ALL THREE bounds checks:
    //    - `buf[i + h]` (`SumBaseRel::Same`, `AddWithOverflow` + `SubWithOverflow`)
    //    - `buf[(i - dist) + h]` (`SumBaseRel::SubMonotone`)
    //    - `buf[prev + h]` (`SumBaseRel::LeGuard`)
    {
        let mut b = builder();
        let e = FuncBuilder::ENTRY;
        let slice = b.param(REF_SLICE, NO_ORIGIN);
        let r = b.param(U32, NO_ORIGIN);
        let i = b.param(U32, NO_ORIGIN);
        let dist = b.param(U32, NO_ORIGIN);
        let prev = b.param(U32, NO_ORIGIN);
        let h = b.param(U32, NO_ORIGIN);
        let len = metadata(&mut b, e, slice);

        let b_r_ok = b.block();
        let b_i_ok = b.block();
        let b_dist_ok = b.block();
        let b_prev_ok = b.block();
        let b_body = b.block();
        let b_exit = b.block();

        let c_r = compare(&mut b, e, BinaryOp::Le, r, len);
        b.terminate(
            e,
            RTerm::Switch {
                scrut: c_r,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, b_exit)],
                default: BlockTarget::bare(b_r_ok),
            },
        );
        let c_i = compare(&mut b, b_r_ok, BinaryOp::Le, i, r);
        b.terminate(
            b_r_ok,
            RTerm::Switch {
                scrut: c_i,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, b_exit)],
                default: BlockTarget::bare(b_i_ok),
            },
        );
        let c_dist = compare(&mut b, b_i_ok, BinaryOp::Le, dist, i);
        b.terminate(
            b_i_ok,
            RTerm::Switch {
                scrut: c_dist,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, b_exit)],
                default: BlockTarget::bare(b_dist_ok),
            },
        );
        let c_prev = compare(&mut b, b_dist_ok, BinaryOp::Le, prev, i);
        b.terminate(
            b_dist_ok,
            RTerm::Switch {
                scrut: c_prev,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, b_exit)],
                default: BlockTarget::bare(b_prev_ok),
            },
        );

        let diff_pair = b.op(
            b_prev_ok,
            OpKind::Binary {
                op: BinaryOp::SubWithOverflow,
                l: r,
                r: i,
                ty: U32,
            },
            TUP_U32_BOOL,
            NO_ORIGIN,
        );
        let diff = b.op(
            b_prev_ok,
            OpKind::Field {
                base: diff_pair,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        let c258 = constant(&mut b, b_prev_ok, 258);
        let g = b.op(
            b_prev_ok,
            OpKind::Intrinsic {
                name: int_min_sym,
                types: vec![U32],
                fallback: None,
                args: vec![c258, diff],
                track_caller: CallerLocation::NotTracked,
            },
            U32,
            NO_ORIGIN,
        );
        let c_h = compare(&mut b, b_prev_ok, BinaryOp::Lt, h, g);
        b.terminate(
            b_prev_ok,
            RTerm::Switch {
                scrut: c_h,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, b_exit)],
                default: BlockTarget::bare(b_body),
            },
        );

        // 1) `i + h < len`
        let sum1_p = b.op(
            b_body,
            OpKind::Binary {
                op: BinaryOp::AddWithOverflow,
                l: i,
                r: h,
                ty: U32,
            },
            TUP_U32_BOOL,
            NO_ORIGIN,
        );
        let sum1 = b.op(
            b_body,
            OpKind::Field {
                base: sum1_p,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        bounds_assert(&mut b, b_body, sum1, len);

        // 2) `(i - dist) + h < len`
        let sub_base_p = b.op(
            b_body,
            OpKind::Binary {
                op: BinaryOp::SubWithOverflow,
                l: i,
                r: dist,
                ty: U32,
            },
            TUP_U32_BOOL,
            NO_ORIGIN,
        );
        let sub_base = b.op(
            b_body,
            OpKind::Field {
                base: sub_base_p,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        let sum2_p = b.op(
            b_body,
            OpKind::Binary {
                op: BinaryOp::AddWithOverflow,
                l: sub_base,
                r: h,
                ty: U32,
            },
            TUP_U32_BOOL,
            NO_ORIGIN,
        );
        let sum2 = b.op(
            b_body,
            OpKind::Field {
                base: sum2_p,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        bounds_assert(&mut b, b_body, sum2, len);

        // 3) `prev + h < len`
        let sum3 = b.op(
            b_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: prev,
                r: h,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        bounds_assert(&mut b, b_body, sum3, len);

        b.terminate(b_body, RTerm::Return(Some(sum1)));
        b.terminate(b_exit, RTerm::Return(Some(len)));

        let mut func = finished(b);
        let mut witnesses = WitnessBatch::new();
        let stats = run_with_interns_and_facts(&mut func, &tbl, &interns, None, &mut witnesses);
        assert_eq!(
            stats.asserts_removed, 3,
            "all 3 integer_min SumCancel bounds checks (Same, SubMonotone, LeGuard) must elide: {stats:?}"
        );
        assert_eq!(asserts(&func), 0);
        witnesses
            .check_with_interns(&func, &tbl, Some(&interns), None)
            .expect("all integer_min SumCancel witnesses must verify");

        // Corrupted witness: dropping `interns` must fail closed on `MinIntrinsic`!
        assert!(
            witnesses.check(&func, &tbl).is_err(),
            "MinIntrinsic witness without interns must fail closed"
        );
    }
}

#[test]
fn one_sided_if_clamp_sum_cancel_elides_with_witness() {
    let tbl = table();
    // One-sided `if` clamp (`let mut g = 258; if r - i < g { g = r - i; }`) + `h < g` ->
    // eliminates `buf[i + h]` with valid witness!
    {
        let mut b = builder();
        let e = FuncBuilder::ENTRY;
        let slice = b.param(REF_SLICE, NO_ORIGIN);
        let r = b.param(U32, NO_ORIGIN);
        let i = b.param(U32, NO_ORIGIN);
        let h = b.param(U32, NO_ORIGIN);
        let len = metadata(&mut b, e, slice);

        let b_r_ok = b.block();
        let b_i_ok = b.block();
        let b_clamp_then = b.block();
        let b_merge = b.block();
        let g = b.block_param(b_merge, U32, NO_ORIGIN);
        let b_body = b.block();
        let b_exit = b.block();

        let c_r = compare(&mut b, e, BinaryOp::Le, r, len);
        b.terminate(
            e,
            RTerm::Switch {
                scrut: c_r,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, b_exit)],
                default: BlockTarget::bare(b_r_ok),
            },
        );
        let c_i = compare(&mut b, b_r_ok, BinaryOp::Le, i, r);
        b.terminate(
            b_r_ok,
            RTerm::Switch {
                scrut: c_i,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, b_exit)],
                default: BlockTarget::bare(b_i_ok),
            },
        );
        let diff = b.op(
            b_i_ok,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: r,
                r: i,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let c258 = constant(&mut b, b_i_ok, 258);
        let lt_clamp = compare(&mut b, b_i_ok, BinaryOp::Lt, diff, c258);
        // One-sided clamp: false edge jumps directly from Switch `b_i_ok` to `b_merge(258)`,
        // true edge goes via `b_clamp_then` -> `b_merge(diff)`.
        b.terminate(
            b_i_ok,
            RTerm::Switch {
                scrut: lt_clamp,
                scrut_ty: U32,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::new(b_merge, vec![c258]),
                }],
                default: BlockTarget::bare(b_clamp_then),
            },
        );
        b.terminate(
            b_clamp_then,
            RTerm::Goto(BlockTarget::new(b_merge, vec![diff])),
        );
        let c_h = compare(&mut b, b_merge, BinaryOp::Lt, h, g);
        b.terminate(
            b_merge,
            RTerm::Switch {
                scrut: c_h,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, b_exit)],
                default: BlockTarget::bare(b_body),
            },
        );
        let sum = b.op(
            b_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: h,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        bounds_assert(&mut b, b_body, sum, len);
        b.terminate(b_body, RTerm::Return(Some(sum)));
        b.terminate(b_exit, RTerm::Return(Some(len)));

        let mut func = finished(b);
        let mut witnesses = WitnessBatch::new();
        let stats = run(&mut func, &tbl, &mut witnesses);
        assert_eq!(
            stats.asserts_removed, 1,
            "one-sided if-clamp min(258, r - i) must elide buf[i + h]: {stats:?}"
        );
        assert_eq!(asserts(&func), 0);
        witnesses
            .check(&func, &tbl)
            .expect("one-sided if-clamp witness must verify");
    }
}

#[test]
fn mutated_const_aggregate_struct_field_does_not_prove_smi_i31() {
    use crate::jir::types::{AdtKind, FieldDescriptor, FieldKey, IntWidth};
    use mires_object::jir::semantic::ConstTree;

    const U16: TypeId = TypeId(70);
    const ADLER_TY: TypeId = TypeId(71);
    const MUT_ADLER: TypeId = TypeId(72);

    let mut interns = Interns::new();
    let f_a = interns.strings.intern("a".to_owned());
    let f_b = interns.strings.intern("b".to_owned());
    let mut tbl = table();
    let plain_js = |id: TypeId, int: Option<IntFacts>, pointer_form: Option<PointerForm>| JsFacts {
        shape: match (int, pointer_form) {
            (Some(i), _) => JsShape::Int(i),
            (None, Some(p)) => JsShape::Pointer(p),
            (None, None) => JsShape::Plain,
        },
        ..JsFacts::plain(id)
    };
    tbl.insert(TypeDescriptor {
        id: U16,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W16,
        },
        layout: LayoutFacts::sized(2, std::num::NonZeroU64::new(2).unwrap()),
        js: plain_js(
            U16,
            Some(IntFacts {
                signed: false,
                width: IntWidth::W16,
            }),
            None,
        ),
    });
    let adler_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(f_a),
            ty: U16,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(f_b),
            ty: U16,
            offset: 2,
        },
    ];
    tbl.insert(TypeDescriptor {
        id: ADLER_TY,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 99,
                local_hash: 1002,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::from(adler_fields),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(2).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..plain_js(ADLER_TY, None, None)
        },
    });
    tbl.insert(TypeDescriptor {
        id: MUT_ADLER,
        name: None,
        kind: TypeKind::Reference {
            pointee: ADLER_TY,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(MUT_ADLER, None, Some(PointerForm::Thin)),
    });

    let build = |mutate_via_borrow: bool| {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        // `let mut s = Adler32 { a: 1, b: 0 };` (const fn -> ConstTree::Aggregate)
        let s = b.op(
            entry,
            OpKind::Const(ConstTree::Aggregate(vec![
                ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W16,
                },
                ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W16,
                },
            ])),
            ADLER_TY,
            NO_ORIGIN,
        );
        if mutate_via_borrow {
            let s_mut = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_ADLER,
                NO_ORIGIN,
            );
            b.effect(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 1001,
                            },
                            instantiation: 0,
                        },
                        link_name: StrId(0),
                    },
                    args: vec![s_mut],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                NO_ORIGIN,
            );
        }
        let fa = b.op(
            entry,
            OpKind::Field {
                base: s,
                variant: None,
                field: 0,
            },
            U16,
            NO_ORIGIN,
        );
        let fb = b.op(
            entry,
            OpKind::Field {
                base: s,
                variant: None,
                field: 1,
            },
            U16,
            NO_ORIGIN,
        );
        let ua = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: fa,
                from: U16,
                to: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let ub = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: fb,
                from: U16,
                to: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let c16 = constant(&mut b, entry, 16);
        let hi = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Shl,
                l: ub,
                r: c16,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let packed = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::BitOr,
                l: hi,
                r: ua,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(Some(packed)));
        (finished(b), hi, packed)
    };

    // Mutated ConstTree::Aggregate (`adler2` / `core_iter_range` regression): `b` can hold
    // any `u16` (`>= 0x8000`), so neither `(b as u32) << 16` nor `((b as u32) << 16) | a`
    // may be marked `SmiI31`.
    let (f_mut, hi_mut, packed_mut) = build(true);
    let smi_mut = nonneg_i31_u32_values(&f_mut, &tbl, &interns, None);
    assert!(
        !smi_mut.contains(&hi_mut),
        "mutated ConstTree::Aggregate field `b << 16` must NOT be SmiI31"
    );
    assert!(
        !smi_mut.contains(&packed_mut),
        "mutated ConstTree::Aggregate `(b << 16) | a` must NOT be SmiI31"
    );

    // Unmutated ConstTree::Aggregate: `b == 0` stays constant, so `hi` and `packed` are SmiI31.
    let (f_const, hi_const, packed_const) = build(false);
    let smi_const = nonneg_i31_u32_values(&f_const, &tbl, &interns, None);
    assert!(
        smi_const.contains(&hi_const) && smi_const.contains(&packed_const),
        "unmutated ConstTree::Aggregate with b=0, a=1 should remain SmiI31"
    );
}

struct NestedArenaTypes {
    table: TypeTable,
    interns: Interns,
    bool_ty: TypeId,
    tup_u32_bool: TypeId,
    ref_mut_u32: TypeId,
    node: TypeId,
    ref_slice_node: TypeId,
    ref_mut_slice_node: TypeId,
    vec_node: TypeId,
    ref_vec_node: TypeId,
    ref_mut_vec_node: TypeId,
    arena: TypeId,
    ref_mut_arena: TypeId,
    graph: TypeId,
    ref_mut_graph: TypeId,
    ref_mut_runtime: TypeId,
    nonzero_u32: TypeId,
    opt_nonzero_u32: TypeId,
}

#[expect(
    clippy::too_many_lines,
    reason = "test helper assembling nested arena/graph/NonZeroU32 TypeTable descriptors"
)]
fn nested_arena_types() -> NestedArenaTypes {
    use crate::jir::types::{
        AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx, FieldKey, Niche,
        TransparentField, VariantDescriptor, VariantIdx,
    };
    let mut table = table();
    let mut interns = Interns::default();
    let s_flags = interns.intern_str("flags");
    let s_next = interns.intern_str("next");
    let s_slots = interns.intern_str("slots");
    let s_nodes = interns.intern_str("nodes");
    let s_links = interns.intern_str("links");
    let s_graph = interns.intern_str("graph");
    let s_node = interns.intern_str("Node");
    let s_vec = interns.intern_str("Vec");
    let s_arena = interns.intern_str("Arena");
    let s_graph_ty = interns.intern_str("Graph");
    let s_runtime = interns.intern_str("Runtime");
    let s_nz = interns.intern_str("core::num::nonzero::NonZero<u32>");
    let s_nz_short = interns.intern_str("NonZero");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");

    let align4 = std::num::NonZeroU64::new(4).unwrap();
    let align8 = std::num::NonZeroU64::new(8).unwrap();
    let sized8 = LayoutFacts::sized(8, align8);

    const BOOL_TY: TypeId = TypeId(20);
    const TUP_U32_BOOL: TypeId = TypeId(21);
    const REF_MUT_U32: TypeId = TypeId(22);
    const NODE: TypeId = TypeId(23);
    const REF_MUT_NODE: TypeId = TypeId(24);
    const SLICE_NODE: TypeId = TypeId(25);
    const REF_SLICE_NODE: TypeId = TypeId(26);
    const REF_MUT_SLICE_NODE: TypeId = TypeId(27);
    const VEC_NODE: TypeId = TypeId(28);
    const REF_VEC_NODE: TypeId = TypeId(29);
    const REF_MUT_VEC_NODE: TypeId = TypeId(30);
    const ARENA: TypeId = TypeId(31);
    const REF_MUT_ARENA: TypeId = TypeId(32);
    const GRAPH: TypeId = TypeId(33);
    const REF_MUT_GRAPH: TypeId = TypeId(34);
    const RUNTIME: TypeId = TypeId(35);
    const REF_MUT_RUNTIME: TypeId = TypeId(36);
    const NONZERO_U32: TypeId = TypeId(37);
    const OPT_NONZERO_U32: TypeId = TypeId(38);

    table.insert(TypeDescriptor {
        id: BOOL_TY,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: JsFacts::plain(BOOL_TY),
    });
    table.insert(TypeDescriptor {
        id: TUP_U32_BOOL,
        name: None,
        kind: TypeKind::Tuple(vec![U32, BOOL_TY]),
        layout: LayoutFacts::sized(8, align4),
        js: JsFacts::plain(TUP_U32_BOOL),
    });
    let mut ref_u32_js = JsFacts::plain(REF_MUT_U32);
    ref_u32_js.shape = JsShape::Pointer(PointerForm::Slot);
    table.insert(TypeDescriptor {
        id: REF_MUT_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: true,
        },
        layout: sized8,
        js: ref_u32_js,
    });
    table.insert(TypeDescriptor {
        id: NODE,
        name: Some(s_node),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_node,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_flags),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_next),
                        ty: U32,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, align4),
        js: JsFacts::plain(NODE),
    });
    let mut ref_mut_node_js = JsFacts::plain(REF_MUT_NODE);
    ref_mut_node_js.shape = JsShape::Pointer(PointerForm::Thin);
    table.insert(TypeDescriptor {
        id: REF_MUT_NODE,
        name: None,
        kind: TypeKind::Reference {
            pointee: NODE,
            mutable: true,
        },
        layout: sized8,
        js: ref_mut_node_js,
    });
    table.insert(TypeDescriptor {
        id: SLICE_NODE,
        name: None,
        kind: TypeKind::Slice(NODE),
        layout: LayoutFacts::default(),
        js: JsFacts::plain(SLICE_NODE),
    });
    for (id, mutable) in [(REF_SLICE_NODE, false), (REF_MUT_SLICE_NODE, true)] {
        let mut sjs = JsFacts::plain(id);
        sjs.shape = JsShape::Pointer(PointerForm::FatSlice);
        table.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_NODE,
                mutable,
            },
            layout: LayoutFacts::sized(16, align8),
            js: sjs,
        });
    }
    table.insert(TypeDescriptor {
        id: VEC_NODE,
        name: Some(s_vec),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 2,
            },
            args: vec![NODE],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, align4),
        js: JsFacts::plain(VEC_NODE),
    });
    for (id, pointee, mutable) in [
        (REF_VEC_NODE, VEC_NODE, false),
        (REF_MUT_VEC_NODE, VEC_NODE, true),
        (REF_MUT_ARENA, ARENA, true),
        (REF_MUT_GRAPH, GRAPH, true),
        (REF_MUT_RUNTIME, RUNTIME, true),
    ] {
        let mut rjs = JsFacts::plain(id);
        rjs.shape = JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: sized8,
            js: rjs,
        });
    }
    table.insert(TypeDescriptor {
        id: ARENA,
        name: Some(s_arena),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 3,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_arena,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_slots),
                    ty: VEC_NODE,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, align4),
        js: JsFacts::plain(ARENA),
    });
    table.insert(TypeDescriptor {
        id: GRAPH,
        name: Some(s_graph_ty),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 4,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_graph_ty,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_nodes),
                        ty: ARENA,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_links),
                        ty: ARENA,
                        offset: 12,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(24, align4),
        js: JsFacts::plain(GRAPH),
    });
    table.insert(TypeDescriptor {
        id: RUNTIME,
        name: Some(s_runtime),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 5,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_runtime,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_graph),
                    ty: GRAPH,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(24, align4),
        js: JsFacts::plain(RUNTIME),
    });
    let mut nz_js = JsFacts::plain(U32);
    nz_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    nz_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: U32,
    });
    table.insert(TypeDescriptor {
        id: NONZERO_U32,
        name: Some(s_nz),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 6,
            },
            args: vec![U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nz_short,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: U32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: nz_js,
    });
    table.insert(TypeDescriptor {
        id: OPT_NONZERO_U32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 7,
            },
            args: vec![NONZERO_U32],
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
                            ty: NONZERO_U32,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Niche(Niche {
                    untagged_variant: VariantIdx(1),
                    niche_field: vec![FieldIdx(0), FieldIdx(0)],
                    niche_start: 0,
                    valid_range: (1, u128::from(u32::MAX)),
                }),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts::plain(OPT_NONZERO_U32),
    });

    NestedArenaTypes {
        table,
        interns,
        bool_ty: BOOL_TY,
        tup_u32_bool: TUP_U32_BOOL,
        ref_mut_u32: REF_MUT_U32,
        node: NODE,
        ref_slice_node: REF_SLICE_NODE,
        ref_mut_slice_node: REF_MUT_SLICE_NODE,
        vec_node: VEC_NODE,
        ref_vec_node: REF_VEC_NODE,
        ref_mut_vec_node: REF_MUT_VEC_NODE,
        arena: ARENA,
        ref_mut_arena: REF_MUT_ARENA,
        graph: GRAPH,
        ref_mut_graph: REF_MUT_GRAPH,
        ref_mut_runtime: REF_MUT_RUNTIME,
        nonzero_u32: NONZERO_U32,
        opt_nonzero_u32: OPT_NONZERO_U32,
    }
}

fn borrow_nested_slots(
    b: &mut FuncBuilder,
    blk: RBlockId,
    rt: ValueId,
    t: &NestedArenaTypes,
    arena_field: u32,
    mutable: bool,
    chained: bool,
) -> ValueId {
    let vec_ref_ty = if mutable {
        t.ref_mut_vec_node
    } else {
        t.ref_vec_node
    };
    if chained {
        let g = b.op(
            blk,
            OpKind::BorrowView {
                root: Root::Value(rt),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.graph,
                    },
                ],
                mutable,
            },
            t.ref_mut_graph,
            NO_ORIGIN,
        );
        let a = b.op(
            blk,
            OpKind::BorrowView {
                root: Root::Value(g),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: arena_field,
                        ty: t.arena,
                    },
                ],
                mutable,
            },
            t.ref_mut_arena,
            NO_ORIGIN,
        );
        b.op(
            blk,
            OpKind::BorrowView {
                root: Root::Value(a),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.vec_node,
                    },
                ],
                mutable,
            },
            vec_ref_ty,
            NO_ORIGIN,
        )
    } else {
        b.op(
            blk,
            OpKind::BorrowView {
                root: Root::Value(rt),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.graph,
                    },
                    Proj::Field {
                        field: arena_field,
                        ty: t.arena,
                    },
                    Proj::Field {
                        field: 0,
                        ty: t.vec_node,
                    },
                ],
                mutable,
            },
            vec_ref_ty,
            NO_ORIGIN,
        )
    }
}

fn vec_slice_and_len(
    b: &mut FuncBuilder,
    blk: RBlockId,
    vec_ref: ValueId,
    t: &NestedArenaTypes,
    mutable: bool,
) -> (ValueId, ValueId) {
    let (sem, sl_ty) = if mutable {
        (StandardOperation::NativeVecAsMutSlice, t.ref_mut_slice_node)
    } else {
        (StandardOperation::NativeVecAsSlice, t.ref_slice_node)
    };
    let slice = b.op(
        blk,
        OpKind::Call {
            callee: RCallee::Nop,
            args: vec![vec_ref],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(sem),
        },
        sl_ty,
        NO_ORIGIN,
    );
    let len = b.op(
        blk,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: slice,
            ty: sl_ty,
        },
        U32,
        NO_ORIGIN,
    );
    (slice, len)
}

fn emit_bounds_assert(
    b: &mut FuncBuilder,
    blk: RBlockId,
    idx: ValueId,
    len: ValueId,
    bool_ty: TypeId,
) {
    let cond = b.op(
        blk,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: idx,
            r: len,
            ty: U32,
        },
        bool_ty,
        NO_ORIGIN,
    );
    b.effect(
        blk,
        OpKind::Assert {
            cond,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                index: idx,
                length: len,
            },
            track_caller: CallerLocation::None,
        },
        NO_ORIGIN,
    );
}

#[test]
fn multi_level_vec_root_preserves_len_across_element_writes_and_eliminates_redundant_checks() {
    let t = nested_arena_types();
    for chained in [false, true] {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let rt = b.param(t.ref_mut_runtime, NO_ORIGIN);
        let idx = b.param(U32, NO_ORIGIN);
        let c7 = constant(&mut b, entry, 7);

        let v1 = borrow_nested_slots(&mut b, entry, rt, &t, 0, true, chained);
        let (s1, len1) = vec_slice_and_len(&mut b, entry, v1, &t, true);
        emit_bounds_assert(&mut b, entry, idx, len1, t.bool_ty);

        // Element mutation: `a.graph.nodes.slots[idx].flags = 7` must preserve `slots.len`.
        let p_elem = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(s1),
                path: vec![
                    Proj::Deref,
                    Proj::Index(idx),
                    Proj::Field { field: 0, ty: U32 },
                ],
                mutable: true,
            },
            t.ref_mut_u32,
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::StoreThrough { ptr: p_elem, v: c7 },
            NO_ORIGIN,
        );

        let v2 = borrow_nested_slots(&mut b, entry, rt, &t, 0, false, chained);
        let (_, len2) = vec_slice_and_len(&mut b, entry, v2, &t, false);
        emit_bounds_assert(&mut b, entry, idx, len2, t.bool_ty);

        let v3 = borrow_nested_slots(&mut b, entry, rt, &t, 0, true, chained);
        let (_, len3) = vec_slice_and_len(&mut b, entry, v3, &t, true);
        emit_bounds_assert(&mut b, entry, idx, len3, t.bool_ty);

        b.terminate(entry, RTerm::Return(Some(idx)));
        let mut func = finished(b);
        func.verify(&t.table).expect("pre-range verifies");

        let mut witnesses = WitnessBatch::new();
        let stats =
            run_with_interns_and_facts(&mut func, &t.table, &t.interns, None, &mut witnesses);
        func.verify(&t.table).expect("post-range verifies");
        witnesses
            .check_with_interns(&func, &t.table, Some(&t.interns), None)
            .expect("witnesses verify");
        assert_eq!(
            stats.asserts_removed, 2,
            "chained={chained}: 2nd and 3rd bounds checks must be eliminated across element write"
        );
    }
}

#[test]
fn cross_arena_disjoint_vec_mutation_preserves_other_arena_bce() {
    let t = nested_arena_types();
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let rt = b.param(t.ref_mut_runtime, NO_ORIGIN);
    let idx = b.param(U32, NO_ORIGIN);
    let dummy_node = b.param(t.node, NO_ORIGIN);

    let nodes_v1 = borrow_nested_slots(&mut b, entry, rt, &t, 0, false, false);
    let (_, nodes_len1) = vec_slice_and_len(&mut b, entry, nodes_v1, &t, false);
    emit_bounds_assert(&mut b, entry, idx, nodes_len1, t.bool_ty);

    // Mutate sibling arena `a.graph.links.slots` with push + pop.
    let links_v1 = borrow_nested_slots(&mut b, entry, rt, &t, 1, true, false);
    b.effect(
        entry,
        OpKind::Call {
            callee: RCallee::Nop,
            args: vec![links_v1, dummy_node],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
        },
        NO_ORIGIN,
    );
    let links_v2 = borrow_nested_slots(&mut b, entry, rt, &t, 1, true, false);
    b.effect(
        entry,
        OpKind::Call {
            callee: RCallee::Nop,
            args: vec![links_v2],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecPop),
        },
        NO_ORIGIN,
    );

    // Re-check `a.graph.nodes.slots`: disjoint from `links.slots`, so 2nd check is redundant.
    let nodes_v2 = borrow_nested_slots(&mut b, entry, rt, &t, 0, false, false);
    let (_, nodes_len2) = vec_slice_and_len(&mut b, entry, nodes_v2, &t, false);
    emit_bounds_assert(&mut b, entry, idx, nodes_len2, t.bool_ty);

    b.terminate(entry, RTerm::Return(Some(idx)));
    let mut func = finished(b);
    func.verify(&t.table).expect("pre-range verifies");

    let mut witnesses = WitnessBatch::new();
    let stats = run_with_interns_and_facts(&mut func, &t.table, &t.interns, None, &mut witnesses);
    func.verify(&t.table).expect("post-range verifies");
    witnesses
        .check_with_interns(&func, &t.table, Some(&t.interns), None)
        .expect("witnesses verify");
    assert_eq!(
        stats.asserts_removed, 1,
        "mutating disjoint sibling arena `links.slots` must not invalidate `nodes.slots` BCE"
    );
}

#[test]
fn dominating_cross_block_same_key_bce_across_cold_mutation_and_monotone_push() {
    let t = nested_arena_types();
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let hot = b.block();
    let cold = b.block();
    let rt = b.param(t.ref_mut_runtime, NO_ORIGIN);
    let idx = b.param(U32, NO_ORIGIN);
    let flag = b.param(t.bool_ty, NO_ORIGIN);
    let dummy_node = b.param(t.node, NO_ORIGIN);

    let v1 = borrow_nested_slots(&mut b, entry, rt, &t, 0, false, false);
    let (_, len1) = vec_slice_and_len(&mut b, entry, v1, &t, false);
    emit_bounds_assert(&mut b, entry, idx, len1, t.bool_ty);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: flag,
            scrut_ty: t.bool_ty,
            cases: vec![SwitchCase::bare(0, cold)],
            default: BlockTarget::bare(hot),
        },
    );

    // Cold path shrinks `nodes.slots` via `VecPop` so `nodes.slots` is in function-wide
    // `root_len_mutated`.
    let v_cold = borrow_nested_slots(&mut b, cold, rt, &t, 0, true, false);
    b.effect(
        cold,
        OpKind::Call {
            callee: RCallee::Nop,
            args: vec![v_cold],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecPop),
        },
        NO_ORIGIN,
    );
    b.terminate(cold, RTerm::Return(Some(idx)));

    // Hot path does a monotone `NativeVecPush` (`len2 == len1 + 1 >= len1`), then re-checks
    // `idx < len2` (MUST elide!) and also checks `len1 == len2` (MUST NOT fold to `true`!).
    let v_push = borrow_nested_slots(&mut b, hot, rt, &t, 0, true, false);
    b.effect(
        hot,
        OpKind::Call {
            callee: RCallee::Nop,
            args: vec![v_push, dummy_node],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
        },
        NO_ORIGIN,
    );
    let v2 = borrow_nested_slots(&mut b, hot, rt, &t, 0, false, false);
    let (_, len2) = vec_slice_and_len(&mut b, hot, v2, &t, false);
    emit_bounds_assert(&mut b, hot, idx, len2, t.bool_ty);
    let eq_lens = b.op(
        hot,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: len1,
            r: len2,
            ty: U32,
        },
        t.bool_ty,
        NO_ORIGIN,
    );
    let eq_u32 = b.op(
        hot,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: eq_lens,
            from: t.bool_ty,
            to: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b.terminate(hot, RTerm::Return(Some(eq_u32)));

    let mut func = finished(b);
    func.verify(&t.table).expect("pre-range verifies");

    let mut witnesses = WitnessBatch::new();
    let stats = run_with_interns_and_facts(&mut func, &t.table, &t.interns, None, &mut witnesses);
    func.verify(&t.table).expect("post-range verifies");
    witnesses
        .check_with_interns(&func, &t.table, Some(&t.interns), None)
        .expect("witnesses verify");
    assert_eq!(
        stats.asserts_removed, 1,
        "monotone push on hot path must keep dominating `idx < len` valid even when cold path pops"
    );
    assert_eq!(
        stats.comparisons_folded, 0,
        "`len1 == len2` across `VecPush` must NEVER be falsely folded to `true`"
    );
}

#[test]
fn vec_pop_clear_prefix_overwrite_and_opaque_call_invalidate_vec_len() {
    #[derive(Clone, Copy, Debug)]
    enum Intervening {
        VecPop,
        VecClear,
        PrefixOverwrite,
        OpaqueCallOnEnclosingGraph,
    }
    let t = nested_arena_types();
    for kind in [
        Intervening::VecPop,
        Intervening::VecClear,
        Intervening::PrefixOverwrite,
        Intervening::OpaqueCallOnEnclosingGraph,
    ] {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let rt = b.param(t.ref_mut_runtime, NO_ORIGIN);
        let idx = b.param(U32, NO_ORIGIN);
        let replacement_arena = b.param(t.arena, NO_ORIGIN);

        let v1 = borrow_nested_slots(&mut b, entry, rt, &t, 0, false, false);
        let (_, len1) = vec_slice_and_len(&mut b, entry, v1, &t, false);
        emit_bounds_assert(&mut b, entry, idx, len1, t.bool_ty);

        match kind {
            Intervening::VecPop => {
                let vm = borrow_nested_slots(&mut b, entry, rt, &t, 0, true, false);
                b.effect(
                    entry,
                    OpKind::Call {
                        callee: RCallee::Nop,
                        args: vec![vm],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::VecPop),
                    },
                    NO_ORIGIN,
                );
            }
            Intervening::VecClear => {
                let vm = borrow_nested_slots(&mut b, entry, rt, &t, 0, true, false);
                b.effect(
                    entry,
                    OpKind::Call {
                        callee: RCallee::Nop,
                        args: vec![vm],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::VecClear),
                    },
                    NO_ORIGIN,
                );
            }
            Intervening::PrefixOverwrite => {
                let p_arena = b.op(
                    entry,
                    OpKind::BorrowView {
                        root: Root::Value(rt),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: t.graph,
                            },
                            Proj::Field {
                                field: 0,
                                ty: t.arena,
                            },
                        ],
                        mutable: true,
                    },
                    t.ref_mut_arena,
                    NO_ORIGIN,
                );
                b.effect(
                    entry,
                    OpKind::StoreThrough {
                        ptr: p_arena,
                        v: replacement_arena,
                    },
                    NO_ORIGIN,
                );
            }
            Intervening::OpaqueCallOnEnclosingGraph => {
                let p_graph = b.op(
                    entry,
                    OpKind::BorrowView {
                        root: Root::Value(rt),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: t.graph,
                            },
                        ],
                        mutable: true,
                    },
                    t.ref_mut_graph,
                    NO_ORIGIN,
                );
                b.effect(
                    entry,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 9,
                                    local_hash: 99,
                                },
                                instantiation: 0,
                            },
                            link_name: StrId(0),
                        },
                        args: vec![p_graph],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    NO_ORIGIN,
                );
            }
        }

        let v2 = borrow_nested_slots(&mut b, entry, rt, &t, 0, false, false);
        let (_, len2) = vec_slice_and_len(&mut b, entry, v2, &t, false);
        emit_bounds_assert(&mut b, entry, idx, len2, t.bool_ty);
        b.terminate(entry, RTerm::Return(Some(idx)));

        let mut func = finished(b);
        func.verify(&t.table).expect("pre-range verifies");

        let mut witnesses = WitnessBatch::new();
        let stats =
            run_with_interns_and_facts(&mut func, &t.table, &t.interns, None, &mut witnesses);
        func.verify(&t.table).expect("post-range verifies");
        assert_eq!(
            stats.asserts_removed, 0,
            "{kind:?} MUST invalidate `vec.len` and keep the second bounds check"
        );
    }
}

#[test]
fn nonzero_u32_and_niche_option_fold_sub_overflow_and_unify_duplicate_checks() {
    let t = nested_arena_types();

    // Positive: `Option<NonZeroU32>` niche payload guarantees `>= 1`, folding `SubWithOverflow(id.get(), 1).1`
    // to `Const(false)` and unifying two separately computed `(id.get() - 1) < len` bounds checks.
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let rt = b.param(t.ref_mut_runtime, NO_ORIGIN);
        let opt_id = b.param(t.opt_nonzero_u32, NO_ORIGIN);
        let c1 = constant(&mut b, entry, 1);

        let nz = b.op(
            entry,
            OpKind::Field {
                base: opt_id,
                variant: Some(1),
                field: 0,
            },
            t.nonzero_u32,
            NO_ORIGIN,
        );
        let raw1 = b.op(
            entry,
            OpKind::Field {
                base: nz,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        let sub1_pair = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::SubWithOverflow,
                l: raw1,
                r: c1,
                ty: U32,
            },
            t.tup_u32_bool,
            NO_ORIGIN,
        );
        let idx1 = b.op(
            entry,
            OpKind::Field {
                base: sub1_pair,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        let ovf1 = b.op(
            entry,
            OpKind::Field {
                base: sub1_pair,
                variant: None,
                field: 1,
            },
            t.bool_ty,
            NO_ORIGIN,
        );
        let v1 = borrow_nested_slots(&mut b, entry, rt, &t, 0, true, false);
        let (s1, len1) = vec_slice_and_len(&mut b, entry, v1, &t, true);
        emit_bounds_assert(&mut b, entry, idx1, len1, t.bool_ty);

        // Intervening element write.
        let p_elem = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(s1),
                path: vec![
                    Proj::Deref,
                    Proj::Index(idx1),
                    Proj::Field { field: 0, ty: U32 },
                ],
                mutable: true,
            },
            t.ref_mut_u32,
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::StoreThrough { ptr: p_elem, v: c1 },
            NO_ORIGIN,
        );

        // Separately computed `raw2 = id.get(); idx2 = raw2 - 1` (plain `BinaryOp::Sub`).
        let raw2 = b.op(
            entry,
            OpKind::Field {
                base: nz,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        let idx2 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: raw2,
                r: c1,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let v2 = borrow_nested_slots(&mut b, entry, rt, &t, 0, false, false);
        let (_, len2) = vec_slice_and_len(&mut b, entry, v2, &t, false);
        emit_bounds_assert(&mut b, entry, idx2, len2, t.bool_ty);

        let ovf_u32 = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: ovf1,
                from: t.bool_ty,
                to: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(Some(ovf_u32)));

        let mut func = finished(b);
        func.verify(&t.table).expect("pre-range verifies");

        let mut witnesses = WitnessBatch::new();
        let stats =
            run_with_interns_and_facts(&mut func, &t.table, &t.interns, None, &mut witnesses);
        func.verify(&t.table).expect("post-range verifies");
        witnesses
            .check_with_interns(&func, &t.table, Some(&t.interns), None)
            .expect("witnesses verify");
        assert_eq!(
            stats.asserts_removed, 1,
            "second `(id.get() - 1) < slots.len` check must be eliminated"
        );
        assert!(
            func.blocks[entry].plain_ops.iter().any(|op| {
                op.result == Some(ovf1)
                    && matches!(op.kind, OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
            }),
            "`SubWithOverflow(NonZeroU32::get(), 1).1` must fold to `Const(false)`"
        );
    }

    // Fail-closed negative: plain `u32` (may be 0) must NOT fold `SubWithOverflow(x, 1).1`.
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let x = b.param(U32, NO_ORIGIN);
        let c1 = constant(&mut b, entry, 1);
        let sub_pair = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::SubWithOverflow,
                l: x,
                r: c1,
                ty: U32,
            },
            t.tup_u32_bool,
            NO_ORIGIN,
        );
        let ovf = b.op(
            entry,
            OpKind::Field {
                base: sub_pair,
                variant: None,
                field: 1,
            },
            t.bool_ty,
            NO_ORIGIN,
        );
        let ovf_u32 = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: ovf,
                from: t.bool_ty,
                to: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(Some(ovf_u32)));

        let mut func = finished(b);
        func.verify(&t.table).expect("pre-range verifies");
        let mut witnesses = WitnessBatch::new();
        let stats =
            run_with_interns_and_facts(&mut func, &t.table, &t.interns, None, &mut witnesses);
        assert_eq!(
            stats.comparisons_folded, 0,
            "plain `u32` may be 0, so `SubWithOverflow(x, 1).1` must NOT fold"
        );
    }
}

#[test]
fn transmute_two_layer_newtype_and_mixed_flat_chained_multilevel_bce_verify() {
    use crate::jir::types::{AdtKind, FieldDescriptor, FieldIdx, FieldKey, TransparentField};
    let mut t = nested_arena_types();
    let align4 = std::num::NonZeroU64::new(4).unwrap();
    let s_node_id = t.interns.intern_str("NodeId");
    const NODE_ID: TypeId = TypeId(499);
    const REF_MUT_NODE: TypeId = TypeId(498);
    let mut node_id_js = JsFacts::plain(U32);
    node_id_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    node_id_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t.nonzero_u32,
    });
    t.table.insert(TypeDescriptor {
        id: NODE_ID,
        name: Some(s_node_id),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 99,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_node_id,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: t.nonzero_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: node_id_js,
    });
    t.table.insert(TypeDescriptor {
        id: REF_MUT_NODE,
        name: None,
        kind: TypeKind::Reference {
            pointee: t.node,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts::plain(REF_MUT_NODE),
    });

    // Dominating check uses flat `&a.graph.nodes.slots` (`&Vec`) and computes
    // `Field(id, 0) -> Cast(Transmute, NonZeroU32 -> u32) -> Sub(_, 1)`.
    // Dominated check in a successor block recomputes the ENTIRE 2-layer newtype + transmute + sub
    // chain AND borrows `a.graph.nodes.slots` via chained `&mut` `BorrowView`s (`&mut Vec`)!
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let body = b.block();
    let rt = b.param(t.ref_mut_runtime, NO_ORIGIN);
    let id = b.param(NODE_ID, NO_ORIGIN);
    let c1 = constant(&mut b, entry, 1);

    let nz1 = b.op(
        entry,
        OpKind::Field {
            base: id,
            variant: None,
            field: 0,
        },
        t.nonzero_u32,
        NO_ORIGIN,
    );
    let raw1 = b.op(
        entry,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: nz1,
            from: t.nonzero_u32,
            to: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let idx1 = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Sub,
            l: raw1,
            r: c1,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let v1 = borrow_nested_slots(&mut b, entry, rt, &t, 0, true, false);
    let (sl1, len1) = vec_slice_and_len(&mut b, entry, v1, &t, true);
    emit_bounds_assert(&mut b, entry, idx1, len1, t.bool_ty);
    // Element field store using JIR-R's direct-typed `BorrowView` (`ty == U32`, not `&mut u32`):
    // must NOT invalidate the dominating length check for `a.graph.nodes.slots`.
    let elem_ptr = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(sl1),
            path: vec![Proj::Deref, Proj::Index(idx1)],
            mutable: true,
        },
        REF_MUT_NODE,
        NO_ORIGIN,
    );
    let direct_field_ptr = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(elem_ptr),
            path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
            mutable: true,
        },
        U32,
        NO_ORIGIN,
    );
    b.effect(
        entry,
        OpKind::StoreThrough {
            ptr: direct_field_ptr,
            v: c1,
        },
        NO_ORIGIN,
    );
    b.terminate(entry, RTerm::Goto(BlockTarget::bare(body)));

    let nz2 = b.op(
        body,
        OpKind::Field {
            base: id,
            variant: None,
            field: 0,
        },
        t.nonzero_u32,
        NO_ORIGIN,
    );
    let raw2 = b.op(
        body,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: nz2,
            from: t.nonzero_u32,
            to: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let idx2 = b.op(
        body,
        OpKind::Binary {
            op: BinaryOp::Sub,
            l: raw2,
            r: c1,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let v2 = borrow_nested_slots(&mut b, body, rt, &t, 0, true, true);
    let (_, len2) = vec_slice_and_len(&mut b, body, v2, &t, true);
    emit_bounds_assert(&mut b, body, idx2, len2, t.bool_ty);
    b.terminate(body, RTerm::Return(Some(idx2)));

    let mut func = finished(b);
    func.verify(&t.table).expect("pre-range verifies");
    let mut witnesses = WitnessBatch::new();
    let stats = run_with_interns_and_facts(&mut func, &t.table, &t.interns, None, &mut witnesses);
    func.verify(&t.table).expect("post-range verifies");
    witnesses
        .check_with_interns(&func, &t.table, Some(&t.interns), None)
        .expect("mixed flat/chained multi-level Transmute newtype witness must verify");
    assert_eq!(
        stats.asserts_removed, 1,
        "recomputed 2-layer newtype Transmute + mixed flat/chained multi-level check must elide"
    );
}

#[test]
fn whole_program_monotone_len_vec_bce_across_calls_and_fail_closed_controls() {
    use crate::jir::types::{AdtKind, FieldDescriptor, FieldKey};
    let mut t = nested_arena_types();
    let node_def = match t.table.get(t.node).map(|d| &d.kind) {
        Some(TypeKind::Adt { def, .. }) => *def,
        other => panic!("expected Node ADT, got {other:?}"),
    };
    let mut monotone_facts = ProgramBoundsFacts::default();
    monotone_facts.monotone_len_vecs.insert(node_def);
    let empty_facts = ProgramBoundsFacts::default();

    // Helper building:
    //   assert!(idx < a.graph.nodes.slots.len());
    //   opaque_internal_call(a);
    //   assert!(idx < a.graph.nodes.slots.len());   // check #2 (same arena)
    //   assert!(idx < a.graph.links.slots.len());   // check #3 (SIBLING field — MUST NOT elide!)
    //   let eq = len1 == len2;                      // MUST NOT fold to true!
    let build_across_call = |t: &NestedArenaTypes| {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let rt = b.param(t.ref_mut_runtime, NO_ORIGIN);
        let idx = b.param(U32, NO_ORIGIN);

        let v1 = borrow_nested_slots(&mut b, entry, rt, t, 0, false, false);
        let (_, len1) = vec_slice_and_len(&mut b, entry, v1, t, false);
        emit_bounds_assert(&mut b, entry, idx, len1, t.bool_ty);

        // Opaque internal direct call taking `&mut Runtime`.
        b.effect(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: 777,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![rt],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );

        // Post-call check #2 on SAME multi-level Vec (`arena_field = 0`, chained `&mut`).
        let v2 = borrow_nested_slots(&mut b, entry, rt, t, 0, true, true);
        let (_, len2) = vec_slice_and_len(&mut b, entry, v2, t, true);
        emit_bounds_assert(&mut b, entry, idx, len2, t.bool_ty);

        // Post-call check #3 on SIBLING arena field (`arena_field = 1`): distinct Vec, must stay!
        let v3 = borrow_nested_slots(&mut b, entry, rt, t, 1, false, false);
        let (_, len3) = vec_slice_and_len(&mut b, entry, v3, t, false);
        emit_bounds_assert(&mut b, entry, idx, len3, t.bool_ty);

        // Exact equality `len1 == len2` must NEVER fold across a call even when monotone!
        let eq = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: len1,
                r: len2,
                ty: U32,
            },
            t.bool_ty,
            NO_ORIGIN,
        );
        let eq_u32 = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: eq,
                from: t.bool_ty,
                to: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(Some(eq_u32)));
        (finished(b), eq)
    };

    // 1. Positive: with `node_def` in `monotone_len_vecs`, check #2 elides cleanly across the
    //    intervening call, sibling check #3 stays, and `len1 == len2` does NOT fold!
    {
        let (mut func, eq) = build_across_call(&t);
        func.verify(&t.table).expect("pre-range verifies");
        let mut witnesses = WitnessBatch::new();
        let stats = run_with_interns_and_facts(
            &mut func,
            &t.table,
            &t.interns,
            Some(&monotone_facts),
            &mut witnesses,
        );
        func.verify(&t.table).expect("post-range verifies");
        witnesses
            .check_with_interns(&func, &t.table, Some(&t.interns), Some(&monotone_facts))
            .expect("monotone-length BCE witness must verify under strict mode");
        assert_eq!(
            stats.asserts_removed, 1,
            "check #2 on monotone Vec<Node> must elide across call while sibling check #3 stays"
        );
        assert_eq!(asserts(&func), 2);
        assert!(
            !func.blocks[FuncBuilder::ENTRY]
                .plain_ops
                .iter()
                .any(|op| { op.result == Some(eq) && matches!(op.kind, OpKind::Const(_)) }),
            "monotone-length Vec must NEVER equate pre-call len1 with post-call len2"
        );
    }

    // 2. Fail-closed negative 1: WITHOUT `monotone_len_vecs`, check #2 MUST stay!
    {
        let (mut func, _) = build_across_call(&t);
        let mut witnesses = WitnessBatch::new();
        let stats = run_with_interns_and_facts(
            &mut func,
            &t.table,
            &t.interns,
            Some(&empty_facts),
            &mut witnesses,
        );
        assert_eq!(
            stats.asserts_removed, 0,
            "without monotone_len_vecs, post-call check must NOT elide"
        );
        assert_eq!(asserts(&func), 3);
    }

    // 3. Fail-closed negative 2: `RefHolder { v: &mut Vec<Node> }` (`has_inner_deref() == true`):
    //    a callee taking `&mut RefHolder` could retarget `holder.v` to a shorter `Vec<Node>`, so
    //    even with `node_def` in `monotone_len_vecs`, post-call BCE MUST fail closed!
    {
        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let s_holder = t.interns.intern_str("RefHolder");
        let s_v = t.interns.intern_str("v");
        const REF_HOLDER: TypeId = TypeId(496);
        const REF_MUT_HOLDER: TypeId = TypeId(497);
        const REF_REF_MUT_VEC: TypeId = TypeId(498);
        t.table.insert(TypeDescriptor {
            id: REF_HOLDER,
            name: Some(s_holder),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 98,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_holder,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_v),
                        ty: t.ref_mut_vec_node,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts::plain(REF_HOLDER),
        });
        for (id, pointee, mutable) in [
            (REF_MUT_HOLDER, REF_HOLDER, true),
            (REF_REF_MUT_VEC, t.ref_mut_vec_node, false),
        ] {
            let mut rjs = JsFacts::plain(id);
            rjs.shape = JsShape::Pointer(PointerForm::Thin);
            t.table.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(4, align4),
                js: rjs,
            });
        }

        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let holder = b.param(REF_MUT_HOLDER, NO_ORIGIN);
        let idx = b.param(U32, NO_ORIGIN);

        let p1 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(holder),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.ref_mut_vec_node,
                    },
                ],
                mutable: false,
            },
            REF_REF_MUT_VEC,
            NO_ORIGIN,
        );
        let v1 = b.op(entry, OpKind::Deref(p1), t.ref_mut_vec_node, NO_ORIGIN);
        let (_, len1) = vec_slice_and_len(&mut b, entry, v1, &t, false);
        emit_bounds_assert(&mut b, entry, idx, len1, t.bool_ty);

        b.effect(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: 778,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![holder],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );

        let p2 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(holder),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.ref_mut_vec_node,
                    },
                ],
                mutable: false,
            },
            REF_REF_MUT_VEC,
            NO_ORIGIN,
        );
        let v2 = b.op(entry, OpKind::Deref(p2), t.ref_mut_vec_node, NO_ORIGIN);
        let (_, len2) = vec_slice_and_len(&mut b, entry, v2, &t, false);
        emit_bounds_assert(&mut b, entry, idx, len2, t.bool_ty);
        b.terminate(entry, RTerm::Return(Some(idx)));

        let mut func = finished(b);
        func.verify(&t.table).expect("pre-range verifies");
        let mut witnesses = WitnessBatch::new();
        let stats = run_with_interns_and_facts(
            &mut func,
            &t.table,
            &t.interns,
            Some(&monotone_facts),
            &mut witnesses,
        );
        assert_eq!(
            stats.asserts_removed, 0,
            "inner-deref `holder.v` may be retargeted by callee and MUST NOT elide across call"
        );
    }
}

#[test]
fn yjs_loop_downcast_vec_and_diamond_phi_bounds_elide_with_strict_witness() {
    use crate::jir::types::{
        AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, VariantDescriptor, VariantIdx,
    };

    let mut t = nested_arena_types();
    let align4 = std::num::NonZeroU64::new(4).unwrap();
    const OPT_REF_MUT_VEC: TypeId = TypeId(90);
    const REF_OPT_REF_MUT_VEC: TypeId = TypeId(91);
    const REF_REF_MUT_VEC: TypeId = TypeId(92);

    let s_none = t.interns.intern_str("None");
    let s_some = t.interns.intern_str("Some");
    let opt_desc = TypeDescriptor {
        id: OPT_REF_MUT_VEC,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 90,
            },
            args: vec![t.ref_mut_vec_node],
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
                            ty: t.ref_mut_vec_node,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, align4),
        js: JsFacts::plain(OPT_REF_MUT_VEC),
    };
    t.table.insert(opt_desc.clone());
    t.interns.types.insert(opt_desc);
    for (id, pointee, form) in [
        (REF_OPT_REF_MUT_VEC, OPT_REF_MUT_VEC, PointerForm::Thin),
        (REF_REF_MUT_VEC, t.ref_mut_vec_node, PointerForm::Slot),
    ] {
        let mut js = JsFacts::plain(id);
        js.shape = JsShape::Pointer(form);
        let desc = TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js,
        };
        t.table.insert(desc.clone());
        t.interns.types.insert(desc);
    }

    let build_yjs_loop = |t: &NestedArenaTypes, poison_then_branch: bool| {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let opt_ref = b.param(REF_OPT_REF_MUT_VEC, NO_ORIGIN);
        let cond_flag = b.param(t.bool_ty, NO_ORIGIN);
        let unknown_idx = b.param(U32, NO_ORIGIN);

        let p_e = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(opt_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Downcast {
                        variant: VariantIdx(1).0,
                    },
                    Proj::Field {
                        field: 0,
                        ty: t.ref_mut_vec_node,
                    },
                ],
                mutable: false,
            },
            REF_REF_MUT_VEC,
            NO_ORIGIN,
        );
        let e = b.op(entry, OpKind::Deref(p_e), t.ref_mut_vec_node, NO_ORIGIN);
        let (_, o) = vec_slice_and_len(&mut b, entry, e, t, false);
        let c0 = constant(&mut b, entry, 0);
        let c1 = constant(&mut b, entry, 1);
        let o_ne_0 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Ne,
                l: o,
                r: c0,
                ty: U32,
            },
            t.bool_ty,
            NO_ORIGIN,
        );

        let preheader = b.block();
        let header = b.block();
        let body = b.block();
        let then_blk = b.block();
        let else_blk = b.block();
        let latch = b.block();
        let exit = b.block();
        let empty_ret = b.block();

        b.terminate(
            entry,
            RTerm::Switch {
                scrut: o_ne_0,
                scrut_ty: t.bool_ty,
                cases: vec![SwitchCase::bare(1, preheader)],
                default: BlockTarget::bare(empty_ret),
            },
        );
        b.terminate(
            preheader,
            RTerm::Goto(BlockTarget::new(header, vec![c1, c0])),
        );
        b.terminate(empty_ret, RTerm::Return(Some(c0)));

        let q = b.block_param(header, U32, NO_ORIGIN);
        let n = b.block_param(header, U32, NO_ORIGIN);
        let loop_cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Gt,
                l: o,
                r: q,
                ty: U32,
            },
            t.bool_ty,
            NO_ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: loop_cond,
                scrut_ty: t.bool_ty,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );

        // Inside loop body: both `n < h1` and `q < h2` are redundant!
        let (_, h1) = vec_slice_and_len(&mut b, body, e, t, false);
        emit_bounds_assert(&mut b, body, n, h1, t.bool_ty);
        let (_, h2) = vec_slice_and_len(&mut b, body, e, t, false);
        emit_bounds_assert(&mut b, body, q, h2, t.bool_ty);
        let v_next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: q,
                r: c1,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(
            body,
            RTerm::Switch {
                scrut: cond_flag,
                scrut_ty: t.bool_ty,
                cases: vec![SwitchCase::bare(1, then_blk)],
                default: BlockTarget::bare(else_blk),
            },
        );

        let n_then = if poison_then_branch { unknown_idx } else { q };
        b.terminate(then_blk, RTerm::Goto(BlockTarget::new(latch, vec![n_then])));
        b.terminate(else_blk, RTerm::Goto(BlockTarget::new(latch, vec![n])));
        let n_next = b.block_param(latch, U32, NO_ORIGIN);
        b.terminate(
            latch,
            RTerm::Goto(BlockTarget::new(header, vec![v_next, n_next])),
        );

        // Post-loop exit: `n < f` is STILL guaranteed before any subsequent mutation!
        let (_, f) = vec_slice_and_len(&mut b, exit, e, t, false);
        emit_bounds_assert(&mut b, exit, n, f, t.bool_ty);
        // Post-assert mutating call (must NOT retroactively block the loop or exit assert!).
        b.effect(
            exit,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: 999,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![e],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(exit, RTerm::Return(Some(n)));
        finished(b)
    };

    // Positive: all 3 bounds asserts (`n < h1`, `q < h2`, post-loop `n < f`) elide and verify!
    {
        let mut func = build_yjs_loop(&t, false);
        func.verify(&t.table).expect("pre-range verifies");
        let mut witnesses = WitnessBatch::new();
        let stats =
            run_with_interns_and_facts(&mut func, &t.table, &t.interns, None, &mut witnesses);
        func.verify(&t.table).expect("post-range verifies");
        witnesses
            .check_with_interns(&func, &t.table, Some(&t.interns), None)
            .expect("yjs loop BCE witnesses must verify under strict mode");
        assert_eq!(
            stats.asserts_removed, 3,
            "all 3 bounds checks (`n < h1`, `q < h2`, post-loop `n < f`) must elide"
        );
        assert_eq!(asserts(&func), 0);
    }

    // Fail-closed negative: unbounded update `n = unknown_idx` on one diamond arm keeps both `n` checks!
    {
        let mut func = build_yjs_loop(&t, true);
        func.verify(&t.table).expect("pre-range verifies");
        let mut witnesses = WitnessBatch::new();
        let stats =
            run_with_interns_and_facts(&mut func, &t.table, &t.interns, None, &mut witnesses);
        func.verify(&t.table).expect("post-range verifies");
        witnesses
            .check_with_interns(&func, &t.table, Some(&t.interns), None)
            .expect("partial BCE witness must verify under strict mode");
        assert_eq!(
            stats.asserts_removed, 1,
            "only `q < h2` may elide when `n` receives an unbounded update"
        );
        assert_eq!(asserts(&func), 2);
    }
}

#[test]
fn field_effects_preserves_vec_bce_across_non_resizing_call_and_fails_closed() {
    use crate::analysis::field_effects::{FieldEffects, FnEffectSummary, VecResizeEffect};

    let mut t = nested_arena_types();
    let s_other = t.interns.intern_str("callee_resizes_other");
    let s_nodes = t.interns.intern_str("callee_resizes_nodes");
    let s_ext = t.interns.intern_str("callee_external");

    let mut fe = FieldEffects::default();
    fe.closed_world = true;
    fe.has_custom_allocator = false;
    let mut eff_other = FnEffectSummary::empty();
    eff_other.vec_resize = VecResizeEffect::Known(BTreeSet::from([TypeId(999)]));
    fe.fn_effects
        .insert("callee_resizes_other".to_owned().into(), eff_other);
    let mut eff_nodes = FnEffectSummary::empty();
    eff_nodes.vec_resize = VecResizeEffect::Known(BTreeSet::from([t.vec_node]));
    fe.fn_effects
        .insert("callee_resizes_nodes".to_owned().into(), eff_nodes);
    fe.fn_effects.insert(
        "callee_external".to_owned().into(),
        FnEffectSummary::default(),
    );

    let build_fn = |t: &NestedArenaTypes, callee_name: StrId| {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let rt = b.param(t.ref_mut_runtime, NO_ORIGIN);
        let idx = b.param(U32, NO_ORIGIN);

        let v1 = borrow_nested_slots(&mut b, entry, rt, t, 0, false, false);
        let (_, len1) = vec_slice_and_len(&mut b, entry, v1, t, false);
        emit_bounds_assert(&mut b, entry, idx, len1, t.bool_ty);

        b.effect(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: 888,
                        },
                        instantiation: 0,
                    },
                    link_name: callee_name,
                },
                args: vec![rt],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );

        let v2 = borrow_nested_slots(&mut b, entry, rt, t, 0, true, true);
        let (_, len2) = vec_slice_and_len(&mut b, entry, v2, t, true);
        emit_bounds_assert(&mut b, entry, idx, len2, t.bool_ty);

        // Sibling `links` Vec check MUST stay!
        let v3 = borrow_nested_slots(&mut b, entry, rt, t, 1, false, false);
        let (_, len3) = vec_slice_and_len(&mut b, entry, v3, t, false);
        emit_bounds_assert(&mut b, entry, idx, len3, t.bool_ty);

        b.terminate(entry, RTerm::Return(Some(idx)));
        finished(b)
    };

    // Positive: callee only resizes unrelated `TypeId(999)` -> check #2 on `nodes` elides!
    {
        let mut func = build_fn(&t, s_other);
        func.verify(&t.table).expect("pre-range verifies");
        let mut witnesses = WitnessBatch::new();
        let stats = run_with_field_effects(&mut func, &t.table, &t.interns, &fe, &mut witnesses);
        func.verify(&t.table).expect("post-range verifies");
        witnesses
            .check_with_all_facts(&func, &t.table, Some(&t.interns), None, None, Some(&fe))
            .expect("FieldEffects cross-call BCE witness must verify under strict mode");
        assert_eq!(
            stats.asserts_removed, 1,
            "2nd check on unaffected Vec<Node> must elide across callee_resizes_other"
        );
        assert_eq!(asserts(&func), 2);
    }

    // Fail-closed negative 1: callee resizes `t.vec_node` -> check #2 MUST stay!
    {
        let mut func = build_fn(&t, s_nodes);
        let mut witnesses = WitnessBatch::new();
        let stats = run_with_field_effects(&mut func, &t.table, &t.interns, &fe, &mut witnesses);
        assert_eq!(
            stats.asserts_removed, 0,
            "callee resizing Vec<Node> MUST block cross-call BCE"
        );
    }

    // Fail-closed negative 2: callee has `may_call_external = true` -> check #2 MUST stay!
    {
        let mut func = build_fn(&t, s_ext);
        let mut witnesses = WitnessBatch::new();
        let stats = run_with_field_effects(&mut func, &t.table, &t.interns, &fe, &mut witnesses);
        assert_eq!(
            stats.asserts_removed, 0,
            "external-calling callee MUST block cross-call BCE"
        );
    }
}

/// End-to-end GVN + Range test for the argmin scan over a `&mut Vec<T>` guarded by `len != 0`
/// with a `len > idx` loop header, inner diamond merge updating `best`, post-loop indexing of
/// `best`, and a post-loop mutating call (`yjs` `find_marker` shape): GVN unifies every
/// `PtrMetadata(NativeVecAs[Mut]Slice)` with the entry `Field(Deref(vec_ref), len)` across the
/// read-only loop, and Range eliminates ALL 3 bounds checks with strict-verifying witnesses.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end GVN+Range+strict-witness regression test modeling full argmin search loop"
)]
fn gvn_plus_range_elides_all_argmin_loop_and_post_loop_bounds_checks_with_witness() {
    use crate::jir::types::{
        AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, HeapAllocator,
        StructCandidate, StructMeta, VariantDescriptor, WireEnumRepr,
    };
    use mires_object::jir::semantic::StandardOperation;

    const OPT_VEC: TypeId = TypeId(80);
    const DOC: TypeId = TypeId(81);
    const REF_MUT_DOC: TypeId = TypeId(82);
    const VEC_ITEM: TypeId = TypeId(83);
    const REF_VEC_ITEM: TypeId = TypeId(84);
    const REF_MUT_VEC_ITEM: TypeId = TypeId(85);
    const SLICE_ITEM: TypeId = TypeId(86);
    const REF_SLICE_ITEM: TypeId = TypeId(87);
    const REF_MUT_SLICE_ITEM: TypeId = TypeId(88);
    const BOOL_TY: TypeId = TypeId(89);

    let mut tbl = table();
    let mut interns = Interns::default();
    let s_buf = interns.intern_str("buf");
    let s_len = interns.intern_str("len");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_markers = interns.intern_str("markers");
    let s_doc = interns.intern_str("Doc");
    let s_vec = interns.intern_str("Vec");
    let align4 = std::num::NonZeroU64::new(4).unwrap();
    let align8 = std::num::NonZeroU64::new(8).unwrap();

    tbl.insert(TypeDescriptor {
        id: BOOL_TY,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: JsFacts::plain(BOOL_TY),
    });
    tbl.insert(TypeDescriptor {
        id: VEC_ITEM,
        name: Some(s_vec),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 11,
                local_hash: 1,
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
            ..JsFacts::plain(VEC_ITEM)
        },
    });
    tbl.insert(TypeDescriptor {
        id: OPT_VEC,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 11,
                local_hash: 2,
            },
            args: vec![VEC_ITEM],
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
                            ty: VEC_ITEM,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(mires_object::jir::types::IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, align4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(OPT_VEC)
        },
    });
    tbl.insert(TypeDescriptor {
        id: DOC,
        name: Some(s_doc),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 11,
                local_hash: 3,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_doc,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_markers),
                    ty: OPT_VEC,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, align4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(DOC)
        },
    });
    for (id, pointee, mutable) in [
        (REF_MUT_DOC, DOC, true),
        (REF_VEC_ITEM, VEC_ITEM, false),
        (REF_MUT_VEC_ITEM, VEC_ITEM, true),
    ] {
        tbl.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(8, align8),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(id)
            },
        });
    }
    tbl.insert(TypeDescriptor {
        id: SLICE_ITEM,
        name: None,
        kind: TypeKind::Slice(U32),
        layout: LayoutFacts::default(),
        js: JsFacts::plain(SLICE_ITEM),
    });
    for (id, mutable) in [(REF_SLICE_ITEM, false), (REF_MUT_SLICE_ITEM, true)] {
        tbl.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_ITEM,
                mutable,
            },
            layout: LayoutFacts::sized(16, align8),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(id)
            },
        });
    }

    let mut b = builder();
    let bb0 = FuncBuilder::ENTRY;
    let doc = b.param(REF_MUT_DOC, NO_ORIGIN);
    let cond_param = b.param(U32, NO_ORIGIN);

    let bb_init = b.block();
    let bb_hdr = b.block();
    let bb_body1 = b.block();
    let bb_body2 = b.block();
    let bb_take_o = b.block();
    let bb_keep_m = b.block();
    let bb_latch = b.block();
    let bb_post = b.block();
    let bb_empty = b.block();

    let o = b.block_param(bb_hdr, U32, NO_ORIGIN);
    let m = b.block_param(bb_hdr, U32, NO_ORIGIN);
    let next_m = b.block_param(bb_latch, U32, NO_ORIGIN);

    // `v_mut = &mut doc.markers.Some.0` (`&mut Vec<u32>` through `Downcast(1)`).
    let v_mut = b.op(
        bb0,
        OpKind::BorrowView {
            root: Root::Value(doc),
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: OPT_VEC,
                },
                Proj::Downcast { variant: 1 },
                Proj::Field {
                    field: 0,
                    ty: VEC_ITEM,
                },
            ],
            mutable: true,
        },
        REF_MUT_VEC_ITEM,
        NO_ORIGIN,
    );
    let v_deref = b.op(bb0, OpKind::Deref(v_mut), VEC_ITEM, NO_ORIGIN);
    let n = b.op(
        bb0,
        OpKind::Field {
            base: v_deref,
            variant: None,
            field: 1,
        },
        U32,
        NO_ORIGIN,
    );
    let c0 = constant(&mut b, bb0, 0);
    let is_empty = b.op(
        bb0,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: n,
            r: c0,
            ty: U32,
        },
        BOOL_TY,
        NO_ORIGIN,
    );
    b.terminate(
        bb0,
        RTerm::Switch {
            scrut: is_empty,
            scrut_ty: BOOL_TY,
            cases: vec![SwitchCase::bare(0, bb_init)],
            default: BlockTarget::bare(bb_empty),
        },
    );

    let init_o = constant(&mut b, bb_init, 1);
    let init_m = constant(&mut b, bb_init, 0);
    b.terminate(
        bb_init,
        RTerm::Goto(BlockTarget::new(bb_hdr, vec![init_o, init_m])),
    );

    let keep_going = b.op(
        bb_hdr,
        OpKind::Binary {
            op: BinaryOp::Gt,
            l: n,
            r: o,
            ty: U32,
        },
        BOOL_TY,
        NO_ORIGIN,
    );
    b.terminate(
        bb_hdr,
        RTerm::Switch {
            scrut: keep_going,
            scrut_ty: BOOL_TY,
            cases: vec![SwitchCase::bare(0, bb_post)],
            default: BlockTarget::bare(bb_body1),
        },
    );

    let c1 = constant(&mut b, bb_body1, 1);
    let next_o = b.op(
        bb_body1,
        OpKind::Binary {
            op: BinaryOp::AddUnchecked,
            l: o,
            r: c1,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let rb1 = b.op(
        bb_body1,
        OpKind::BorrowView {
            root: Root::Value(v_mut),
            path: vec![Proj::Deref],
            mutable: false,
        },
        REF_VEC_ITEM,
        NO_ORIGIN,
    );
    let sl1 = b.op(
        bb_body1,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 11,
                        local_hash: 10,
                    },
                    instantiation: 0,
                },
                link_name: StrId(0),
            },
            args: vec![rb1],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
        },
        REF_SLICE_ITEM,
        NO_ORIGIN,
    );
    let len1 = b.op(
        bb_body1,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: sl1,
            ty: REF_SLICE_ITEM,
        },
        U32,
        NO_ORIGIN,
    );
    emit_bounds_assert(&mut b, bb_body1, m, len1, BOOL_TY);
    b.terminate(bb_body1, RTerm::Goto(BlockTarget::bare(bb_body2)));

    let rb2 = b.op(
        bb_body2,
        OpKind::BorrowView {
            root: Root::Value(v_mut),
            path: vec![Proj::Deref],
            mutable: false,
        },
        REF_VEC_ITEM,
        NO_ORIGIN,
    );
    let sl2 = b.op(
        bb_body2,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 11,
                        local_hash: 10,
                    },
                    instantiation: 0,
                },
                link_name: StrId(0),
            },
            args: vec![rb2],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
        },
        REF_SLICE_ITEM,
        NO_ORIGIN,
    );
    let len2 = b.op(
        bb_body2,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: sl2,
            ty: REF_SLICE_ITEM,
        },
        U32,
        NO_ORIGIN,
    );
    emit_bounds_assert(&mut b, bb_body2, o, len2, BOOL_TY);
    b.terminate(
        bb_body2,
        RTerm::Switch {
            scrut: cond_param,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, bb_keep_m)],
            default: BlockTarget::bare(bb_take_o),
        },
    );
    b.terminate(bb_take_o, RTerm::Goto(BlockTarget::new(bb_latch, vec![o])));
    b.terminate(bb_keep_m, RTerm::Goto(BlockTarget::new(bb_latch, vec![m])));
    b.terminate(
        bb_latch,
        RTerm::Goto(BlockTarget::new(bb_hdr, vec![next_o, next_m])),
    );

    // Post-loop `NativeVecAsMutSlice(v_mut)` bounds check + subsequent mutating call on `&mut Doc`.
    let sl_mut = b.op(
        bb_post,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 11,
                        local_hash: 11,
                    },
                    instantiation: 0,
                },
                link_name: StrId(0),
            },
            args: vec![v_mut],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
        },
        REF_MUT_SLICE_ITEM,
        NO_ORIGIN,
    );
    let len3 = b.op(
        bb_post,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: sl_mut,
            ty: REF_MUT_SLICE_ITEM,
        },
        U32,
        NO_ORIGIN,
    );
    emit_bounds_assert(&mut b, bb_post, m, len3, BOOL_TY);
    b.effect(
        bb_post,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 11,
                        local_hash: 99,
                    },
                    instantiation: 0,
                },
                link_name: StrId(0),
            },
            args: vec![doc],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        NO_ORIGIN,
    );
    b.terminate(bb_post, RTerm::Return(Some(m)));
    b.terminate(bb_empty, RTerm::Return(Some(c0)));

    let mut func = finished(b);
    func.verify(&tbl).expect("pre-opt verifies");

    let mut closed_witnesses = Vec::new();
    assert!(crate::opt::gvn::run_with_interns_and_effects(
        &mut func,
        &tbl,
        Some(&interns),
        None,
        &mut closed_witnesses,
    ));
    func.verify(&tbl).expect("post-GVN verifies");

    let mut witnesses = WitnessBatch::new();
    let stats = run_with_interns_and_facts(&mut func, &tbl, &interns, None, &mut witnesses);
    func.verify(&tbl).expect("post-range verifies");
    witnesses
        .check_with_interns(&func, &tbl, Some(&interns), None)
        .expect("all 3 argmin-loop BCE witnesses must verify under strict mode");
    assert_eq!(
        stats.asserts_removed, 3,
        "both in-loop checks (m < len, o < len) and post-loop check (m < len) must be eliminated: {stats:?}"
    );
    assert_eq!(asserts(&func), 0);
}

#[test]
fn downward_loop_one_based_newtype_indices_elide_with_strict_witness() {
    use crate::jir::types::{AdtKind, FieldDescriptor, FieldIdx, FieldKey, TransparentField};

    const BOOL_TY: TypeId = TypeId(90);
    const NZ_U32: TypeId = TypeId(91);
    const NODE_ID: TypeId = TypeId(92);

    let mut tbl = table();
    let sized4 = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap());
    let sized1 = LayoutFacts::sized(1, std::num::NonZeroU64::MIN);
    tbl.insert(TypeDescriptor {
        id: BOOL_TY,
        name: None,
        kind: TypeKind::Bool,
        layout: sized1,
        js: JsFacts::plain(BOOL_TY),
    });

    let mut nz_js = JsFacts::plain(U32);
    nz_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: U32,
    });
    nz_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    tbl.insert(TypeDescriptor {
        id: NZ_U32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 40,
                local_hash: 1,
            },
            args: vec![U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(1),
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: U32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: sized4,
        js: nz_js,
    });

    let mut nid_js = JsFacts::plain(U32);
    nid_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: NZ_U32,
    });
    nid_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    tbl.insert(TypeDescriptor {
        id: NODE_ID,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 40,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(2),
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: NZ_U32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: sized4,
        js: nid_js,
    });

    let node_id_sub1 = |b: &mut FuncBuilder, blk: RBlockId, id: ValueId| -> ValueId {
        let nz = b.op(
            blk,
            OpKind::Field {
                base: id,
                variant: None,
                field: 0,
            },
            NZ_U32,
            NO_ORIGIN,
        );
        let raw = b.op(
            blk,
            OpKind::Field {
                base: nz,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        let one = constant(b, blk, 1);
        b.op(
            blk,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: raw,
                r: one,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        )
    };

    // 1. Positive: entry asserts `(r - 1) < len`, loop body has sibling-walk unchanged backedge
    //    `Goto(hdr, [h])` AND checked-next backedge `Goto(hdr, [h_next])`, plus in-loop & post-loop
    //    `(h - 1) < len` checks. All 3 redundant checks on `h` must elide with verified
    //    `DownwardLoop { sub_offset: 1, strict: true }` witnesses!
    // 2. Negative: omit the `(h_next - 1) < len` check on the backedge -> ZERO checks may elide!
    for check_backedge_next in [true, false] {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let slice = b.param(REF_SLICE, NO_ORIGIN);
        let r_init = b.param(NODE_ID, NO_ORIGIN);
        let next_param = b.param(NODE_ID, NO_ORIGIN);
        let mode = b.param(U32, NO_ORIGIN);

        let hdr = b.block();
        let arm_keep = b.block();
        let arm_next = b.block();
        let exit = b.block();
        let h = b.block_param(hdr, NODE_ID, NO_ORIGIN);

        let len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE,
            },
            U32,
            NO_ORIGIN,
        );
        let r_idx = node_id_sub1(&mut b, entry, r_init);
        emit_bounds_assert(&mut b, entry, r_idx, len, BOOL_TY);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(hdr, vec![r_init])));

        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: mode,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, exit), SwitchCase::bare(1, arm_keep)],
                default: BlockTarget::bare(arm_next),
            },
        );

        // Arm A (sibling walk): checks `(h - 1) < len`, loops with `h` unchanged.
        let h_idx_keep = node_id_sub1(&mut b, arm_keep, h);
        emit_bounds_assert(&mut b, arm_keep, h_idx_keep, len, BOOL_TY);
        b.terminate(arm_keep, RTerm::Goto(BlockTarget::new(hdr, vec![h])));

        // Arm B (pop/descend): checks `(h - 1) < len`, optionally checks `(next_param - 1) < len`,
        // then loops with `next_param`.
        let h_idx_next = node_id_sub1(&mut b, arm_next, h);
        emit_bounds_assert(&mut b, arm_next, h_idx_next, len, BOOL_TY);
        if check_backedge_next {
            let np_idx = node_id_sub1(&mut b, arm_next, next_param);
            emit_bounds_assert(&mut b, arm_next, np_idx, len, BOOL_TY);
        }
        b.terminate(
            arm_next,
            RTerm::Goto(BlockTarget::new(hdr, vec![next_param])),
        );

        // Post-loop exit: checks `(h - 1) < len`.
        let h_idx_exit = node_id_sub1(&mut b, exit, h);
        emit_bounds_assert(&mut b, exit, h_idx_exit, len, BOOL_TY);
        b.terminate(exit, RTerm::Return(Some(h_idx_exit)));

        let mut func = finished(b);
        func.verify(&tbl).expect("pre-range verifies");
        let mut witnesses = WitnessBatch::new();
        let stats = run(&mut func, &tbl, &mut witnesses);
        func.verify(&tbl).expect("post-range verifies");
        witnesses
            .check(&func, &tbl)
            .expect("1-based DownwardLoop witnesses must verify under strict mode");

        if check_backedge_next {
            assert_eq!(
                stats.asserts_removed, 3,
                "both in-loop and post-loop `(h - 1) < len` checks must elide: {stats:?}"
            );
            assert_eq!(
                asserts(&func),
                2,
                "entry and backedge-next checks must stay"
            );
            assert!(
                witnesses.anchored.iter().all(|w| matches!(
                    w,
                    AnchoredWitness::BoundsRemoved {
                        fact: BoundsFact::DownwardLoop {
                            sub_offset: 1,
                            strict: true,
                            ..
                        },
                        ..
                    }
                )),
                "all removed checks must produce DownwardLoop(sub_offset=1, strict=true): {witnesses:?}"
            );
        } else {
            assert_eq!(
                stats.asserts_removed, 0,
                "SOUNDNESS: unchecked backedge `next_param` must fail closed"
            );
            assert_eq!(asserts(&func), 4);
        }
    }
}

#[test]
fn downward_loop_one_based_step_guards_underflow_with_strict_witness() {
    const BOOL_TY: TypeId = TypeId(93);

    let mut tbl = table();
    tbl.insert(TypeDescriptor {
        id: BOOL_TY,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: JsFacts::plain(BOOL_TY),
    });

    // Downward step soundness for `sub_k = 1`:
    // `h_dec = h - 1` can wrap `(h_dec - 1)` to `u32::MAX` if only `h >= 1` is guarded, so
    // ONLY `h >= 2` (i.e. `h >= sub_k + step_k`) may prove `(h - 1) < len` across `h -= 1`!
    for min_guard in [1u128, 2u128] {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let slice = b.param(REF_SLICE, NO_ORIGIN);
        let start = b.param(U32, NO_ORIGIN);

        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        let h = b.block_param(hdr, U32, NO_ORIGIN);

        let len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE,
            },
            U32,
            NO_ORIGIN,
        );
        let one_e = constant(&mut b, entry, 1);
        let s1 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: start,
                r: one_e,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        emit_bounds_assert(&mut b, entry, s1, len, BOOL_TY);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(hdr, vec![start])));

        let guard_k = constant(&mut b, hdr, min_guard);
        let can_step = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Ge,
                l: h,
                r: guard_k,
                ty: U32,
            },
            BOOL_TY,
            NO_ORIGIN,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: can_step,
                scrut_ty: BOOL_TY,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );

        let one_b = constant(&mut b, body, 1);
        let h_sub1 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: h,
                r: one_b,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        emit_bounds_assert(&mut b, body, h_sub1, len, BOOL_TY);
        b.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![h_sub1])));

        let one_x = constant(&mut b, exit, 1);
        let hx = b.op(
            exit,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: h,
                r: one_x,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        emit_bounds_assert(&mut b, exit, hx, len, BOOL_TY);
        b.terminate(exit, RTerm::Return(Some(hx)));

        let mut func = finished(b);
        func.verify(&tbl).expect("pre-range verifies");
        let mut witnesses = WitnessBatch::new();
        let stats = run(&mut func, &tbl, &mut witnesses);
        func.verify(&tbl).expect("post-range verifies");
        witnesses
            .check(&func, &tbl)
            .expect("1-based downward step witnesses must verify");

        if min_guard == 1 {
            assert_eq!(
                stats.asserts_removed, 0,
                "SOUNDNESS: `h >= 1` allows `h_next = 0`, wrapping `(h_next - 1)` to u32::MAX!"
            );
        } else {
            assert_eq!(
                stats.asserts_removed, 2,
                "`h >= 2` guarantees `h_next >= 1` so both body and exit `(h - 1) < len` elide"
            );
        }
    }
}

#[test]
fn check_dirty_inlined_dominated_sub1_bounds_elides_across_element_write_intrinsic_and_merge() {
    use crate::analysis::field_effects::{FieldEffects, FnEffectSummary, VecResizeEffect};

    let mut t = nested_arena_types();
    let s_likely = t.interns.intern_str("likely");
    let s_other_drop = t.interns.intern_str("drop_other_container");
    let sub_tuple_ty = TypeId(195);
    t.table.insert(TypeDescriptor {
        id: sub_tuple_ty,
        name: None,
        kind: TypeKind::Tuple(vec![U32, t.bool_ty]),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(sub_tuple_ty),
    });
    let ref_mut_u32_ty = TypeId(196);
    let mut rmu_js = JsFacts::plain(ref_mut_u32_ty);
    rmu_js.shape = JsShape::Pointer(PointerForm::Thin);
    t.table.insert(TypeDescriptor {
        id: ref_mut_u32_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: rmu_js,
    });

    let mut fe = FieldEffects::default();
    fe.closed_world = true;
    fe.has_custom_allocator = false;
    let mut eff_other = FnEffectSummary::empty();
    eff_other.vec_resize = VecResizeEffect::Known(BTreeSet::from([TypeId(999)]));
    fe.fn_effects
        .insert("drop_other_container".to_owned().into(), eff_other);

    let build_fn = |with_pop: bool| {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let merge = b.block();
        let rt = b.param(t.ref_mut_runtime, NO_ORIGIN);
        let node_id = b.param(U32, NO_ORIGIN);
        let flag = b.param(t.bool_ty, NO_ORIGIN);
        let other_cell = b.cell(U32, false, NO_ORIGIN);

        // Dominating check in `check_dirty`: `r = SubWithOverflow(node_id, 1).0; Assert(r < e)`.
        let v1 = borrow_nested_slots(&mut b, entry, rt, &t, 0, false, false);
        let (s1, e_len) = vec_slice_and_len(&mut b, entry, v1, &t, false);
        let _ = s1;
        let one1 = constant(&mut b, entry, 1);
        let sub1_ov = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::SubWithOverflow,
                l: node_id,
                r: one1,
                ty: U32,
            },
            sub_tuple_ty,
            NO_ORIGIN,
        );
        let r_idx = b.op(
            entry,
            OpKind::Field {
                base: sub1_ov,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        emit_bounds_assert(&mut b, entry, r_idx, e_len, t.bool_ty);

        // Intervening element write + pure hint intrinsic `likely` + unrelated non-resizing `Drop`.
        let v_mut = borrow_nested_slots(&mut b, entry, rt, &t, 0, true, true);
        let (s_mut, _m_len) = vec_slice_and_len(&mut b, entry, v_mut, &t, true);
        let elem_ptr = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(s_mut),
                path: vec![
                    Proj::Deref,
                    Proj::Index(r_idx),
                    Proj::Field { field: 0, ty: U32 },
                ],
                mutable: true,
            },
            ref_mut_u32_ty,
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: elem_ptr,
                v: one1,
            },
            NO_ORIGIN,
        );
        let _hint = b.op(
            entry,
            OpKind::Intrinsic {
                name: s_likely,
                types: Vec::new(),
                fallback: None,
                args: vec![flag],
                track_caller: CallerLocation::None,
            },
            t.bool_ty,
            NO_ORIGIN,
        );
        b.effect(entry, OpKind::CellAlloc(other_cell), NO_ORIGIN);
        b.effect(
            entry,
            OpKind::Drop {
                root: Root::Cell(other_cell),
                path: Vec::new(),
                glue: crate::jir::semantic::DropGlue::Direct(
                    mires_object::jir::semantic::DirectItemRef {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 9,
                                local_hash: 991,
                            },
                            instantiation: 0,
                        },
                        link_name: s_other_drop,
                    },
                ),
            },
            NO_ORIGIN,
        );

        if with_pop {
            let v_pop = borrow_nested_slots(&mut b, entry, rt, &t, 0, true, true);
            b.effect(
                entry,
                OpKind::Call {
                    callee: RCallee::Nop,
                    args: vec![v_pop],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::VecPop),
                },
                NO_ORIGIN,
            );
        }

        // Jump through a single-value merge block param `b_phi` carrying `node_id` (matching
        // inlined helper entry block parameters!).
        b.terminate(entry, RTerm::Goto(BlockTarget::new(merge, vec![node_id])));
        let b_phi = b.block_param(merge, U32, NO_ORIGIN);

        // Dominated check from inlined helper: `c = SubWithOverflow(b_phi, 1).0; Assert(c < n)`.
        let v2 = borrow_nested_slots(&mut b, merge, rt, &t, 0, true, true);
        let (_, n_len) = vec_slice_and_len(&mut b, merge, v2, &t, true);
        let one2 = constant(&mut b, merge, 1);
        let sub2_ov = b.op(
            merge,
            OpKind::Binary {
                op: BinaryOp::SubWithOverflow,
                l: b_phi,
                r: one2,
                ty: U32,
            },
            sub_tuple_ty,
            NO_ORIGIN,
        );
        let c_idx = b.op(
            merge,
            OpKind::Field {
                base: sub2_ov,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        emit_bounds_assert(&mut b, merge, c_idx, n_len, t.bool_ty);
        b.terminate(merge, RTerm::Return(Some(c_idx)));
        finished(b)
    };

    // Positive: dominated `c < n` check MUST elide with a valid strict witness!
    {
        let mut func = build_fn(false);
        func.verify(&t.table).expect("pre-range verifies");
        let mut witnesses = WitnessBatch::new();
        let stats = run_with_field_effects(&mut func, &t.table, &t.interns, &fe, &mut witnesses);
        func.verify(&t.table).expect("post-range verifies");
        witnesses
            .check_with_all_facts(&func, &t.table, Some(&t.interns), None, None, Some(&fe))
            .expect("check_dirty dominated sub1 BCE witness must verify under strict mode");
        assert_eq!(
            stats.asserts_removed, 1,
            "dominated `SubWithOverflow(b_phi, 1).0 < n` must elide across elem write + likely + unrelated drop"
        );
        assert_eq!(asserts(&func), 1);
    }

    // Negative soundness control: intervening `VecPop` MUST keep both checks!
    {
        let mut func = build_fn(true);
        func.verify(&t.table).expect("pre-range verifies");
        let mut witnesses = WitnessBatch::new();
        let stats = run_with_field_effects(&mut func, &t.table, &t.interns, &fe, &mut witnesses);
        func.verify(&t.table).expect("post-range verifies");
        assert_eq!(
            stats.asserts_removed, 0,
            "SOUNDNESS: intervening VecPop must NOT eliminate the dominated bounds check"
        );
        assert_eq!(asserts(&func), 2);
    }
}

#[test]
fn unsigned_shr_with_untracked_signed_shift_amount_does_not_collapse_phi_to_bottom() {
    let mut tbl = table();
    let u64_ty = TypeId(50);
    let i32_ty = TypeId(51);
    let bool_ty = TypeId(52);
    let sized = LayoutFacts::unknown(true);
    let mk_int = |id: TypeId, signed: bool, width: IntWidth| {
        let mut js = JsFacts::plain(id);
        js.shape = JsShape::Int(IntFacts { signed, width });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer { signed, width },
            layout: sized,
            js,
        }
    };
    tbl.insert(mk_int(u64_ty, false, IntWidth::W64));
    tbl.insert(mk_int(i32_ty, true, IntWidth::W32));
    tbl.insert(TypeDescriptor {
        id: bool_ty,
        name: None,
        kind: TypeKind::Bool,
        layout: sized,
        js: JsFacts::plain(bool_ty),
    });

    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let bb_zero = b.block();
    let bb_shift = b.block();
    let bb_merge = b.block();

    let mant = b.param(u64_ty, NO_ORIGIN);
    let shift = b.param(i32_ty, NO_ORIGIN);
    let flag = b.param(bool_ty, NO_ORIGIN);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: flag,
            scrut_ty: bool_ty,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget::new(bb_zero, Vec::new()),
            }],
            default: BlockTarget::new(bb_shift, Vec::new()),
        },
    );

    let zero64 = b.op(
        bb_zero,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W64,
        }),
        u64_ty,
        NO_ORIGIN,
    );
    b.terminate(
        bb_zero,
        RTerm::Goto(BlockTarget::new(bb_merge, vec![zero64])),
    );

    // `u64 >> i32` (untracked signed RHS in unsigned interval domain).
    let shifted = b.op(
        bb_shift,
        OpKind::Binary {
            op: BinaryOp::Shr,
            l: mant,
            r: shift,
            ty: u64_ty,
        },
        u64_ty,
        NO_ORIGIN,
    );
    b.terminate(
        bb_shift,
        RTerm::Goto(BlockTarget::new(bb_merge, vec![shifted])),
    );

    let merged = b.block_param(bb_merge, u64_ty, NO_ORIGIN);
    let one64 = b.op(
        bb_merge,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W64,
        }),
        u64_ty,
        NO_ORIGIN,
    );
    let zero64_m = b.op(
        bb_merge,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W64,
        }),
        u64_ty,
        NO_ORIGIN,
    );
    let lsb = b.op(
        bb_merge,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l: merged,
            r: one64,
            ty: u64_ty,
        },
        u64_ty,
        NO_ORIGIN,
    );
    let is_odd = b.op(
        bb_merge,
        OpKind::Binary {
            op: BinaryOp::Ne,
            l: lsb,
            r: zero64_m,
            ty: u64_ty,
        },
        bool_ty,
        NO_ORIGIN,
    );
    let ret_u32 = b.op(
        bb_merge,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: is_odd,
            from: bool_ty,
            to: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b.terminate(bb_merge, RTerm::Return(Some(ret_u32)));

    let mut func = finished(b);
    func.verify(&tbl).expect("pre-range verifies");
    let mut witnesses = WitnessBatch::new();
    let stats = run(&mut func, &tbl, &mut witnesses);
    func.verify(&tbl).expect("post-range verifies");
    assert_eq!(
        stats.comparisons_folded, 0,
        "u64 >> i32 must yield top (not bottom) so downstream `(phi & 1) != 0` is NEVER folded to false"
    );
}

#[test]
fn wrapping_add_sub_cancellation_eliminates_subslice_bounds_checks_with_witnesses() {
    let (mut interns, bool_ty, _, _) = table_with_bool_and_signed();
    let unchecked_sub_sym = interns.intern_str("unchecked_sub");
    let tbl = &interns.types;

    // 1. Positive: `m = i + 3; p = m - i; assert(0 < p); assert(1 < p); assert(2 < p);`
    //    Unbounded `i: u32`: even if `i + 3` wraps mod 2^32, `((i + 3) - i) mod 2^32 === 3`,
    //    so all 3 bounds checks eliminate with valid `BoundsFact::Numeric` witnesses!
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let i = b.param(U32, NO_ORIGIN);
        let c0 = constant(&mut b, entry, 0);
        let c1 = constant(&mut b, entry, 1);
        let c2 = constant(&mut b, entry, 2);
        let c3 = constant(&mut b, entry, 3);
        let m = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: c3,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let p = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: m,
                r: i,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        for c in [c0, c1, c2] {
            let cond = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: c,
                    r: p,
                    ty: U32,
                },
                bool_ty,
                NO_ORIGIN,
            );
            b.effect(
                entry,
                OpKind::Assert {
                    cond,
                    expected: true,
                    msg: RAssertMessage::BoundsCheck {
                        length: p,
                        index: c,
                    },
                    track_caller: CallerLocation::None,
                },
                NO_ORIGIN,
            );
        }
        b.terminate(entry, RTerm::Return(Some(p)));

        let mut func = finished(b);
        func.verify(tbl).expect("pre verify");
        let mut witnesses = WitnessBatch::new();
        let stats = run_with_interns_and_facts(&mut func, tbl, &interns, None, &mut witnesses);
        func.verify(tbl).expect("post verify");
        witnesses
            .check_with_interns(&func, tbl, Some(&interns), None)
            .expect("witnesses valid");
        assert_eq!(
            stats.asserts_removed, 3,
            "all 3 bounds checks on `(i + 3) - i` must be eliminated"
        );
    }

    // 2. Positive: `AddWithOverflow(i, 3).0` + `unchecked_sub(m, i)` + negative `3 < p` kept!
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let i = b.param(U32, NO_ORIGIN);
        let c2 = constant(&mut b, entry, 2);
        let c3 = constant(&mut b, entry, 3);
        let pair_ty = TypeId(90);
        let mut interns2 = interns.clone();
        interns2.intern_type(TypeDescriptor {
            id: pair_ty,
            name: None,
            kind: TypeKind::Tuple(vec![U32, bool_ty]),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(pair_ty),
        });
        let add_ovf = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::AddWithOverflow,
                l: i,
                r: c3,
                ty: U32,
            },
            pair_ty,
            NO_ORIGIN,
        );
        let m = b.op(
            entry,
            OpKind::Field {
                base: add_ovf,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        let p = b.op(
            entry,
            OpKind::Intrinsic {
                name: unchecked_sub_sym,
                types: Vec::new(),
                fallback: None,
                args: vec![m, i],
                track_caller: mires_object::jir::origin::CallerLocation::None,
            },
            U32,
            NO_ORIGIN,
        );
        let ok_cond = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: c2,
                r: p,
                ty: U32,
            },
            bool_ty,
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::Assert {
                cond: ok_cond,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: p,
                    index: c2,
                },
                track_caller: CallerLocation::None,
            },
            NO_ORIGIN,
        );
        let bad_cond = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: c3,
                r: p,
                ty: U32,
            },
            bool_ty,
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::Assert {
                cond: bad_cond,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: p,
                    index: c3,
                },
                track_caller: CallerLocation::None,
            },
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(Some(p)));

        let mut func = finished(b);
        func.verify(&interns2.types).expect("pre verify");
        let mut witnesses = WitnessBatch::new();
        let stats =
            run_with_interns_and_facts(&mut func, &interns2.types, &interns2, None, &mut witnesses);
        func.verify(&interns2.types).expect("post verify");
        witnesses
            .check_with_interns(&func, &interns2.types, Some(&interns2), None)
            .expect("witnesses valid");
        assert_eq!(
            stats.asserts_removed, 1,
            "`2 < unchecked_sub(AddWithOverflow(i, 3).0, i)` must elide while `3 < p` stays"
        );
    }
}

#[test]
fn masked_loop_iv_and_transitive_bitmask_bounds_eliminate_with_witnesses() {
    let (interns, bool_ty, _, _) = table_with_bool_and_signed();
    let tbl = &interns.types;

    // 1. Positive: loop-carried masked IV `h = init & (len - 1)` with backedge `h = next & (len - 1)`
    //    under `len != 0` (preheader block `pre`) eliminates `h < len` bounds check cleanly with
    //    witness verification!
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let pre = b.block();
        let loop_hdr = b.block();
        let exit = b.block();
        let init = b.param(U32, NO_ORIGIN);
        let len = b.param(U32, NO_ORIGIN);
        let zero = constant(&mut b, entry, 0);
        let one = constant(&mut b, entry, 1);
        let non_empty = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Ne,
                l: len,
                r: zero,
                ty: U32,
            },
            bool_ty,
            NO_ORIGIN,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: non_empty,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(pre),
            },
        );
        let mask = b.op(
            pre,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: len,
                r: one,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let h0 = b.op(
            pre,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: init,
                r: mask,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(pre, RTerm::Goto(BlockTarget::new(loop_hdr, vec![h0])));
        let h = b.block_param(loop_hdr, U32, NO_ORIGIN);
        let in_bounds = b.op(
            loop_hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: h,
                r: len,
                ty: U32,
            },
            bool_ty,
            NO_ORIGIN,
        );
        b.effect(
            loop_hdr,
            OpKind::Assert {
                cond: in_bounds,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: len,
                    index: h,
                },
                track_caller: CallerLocation::None,
            },
            NO_ORIGIN,
        );
        let stepped = b.op(
            loop_hdr,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: h,
                r: one,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let h_next = b.op(
            loop_hdr,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: stepped,
                r: mask,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let keep_going = b.op(
            loop_hdr,
            OpKind::Binary {
                op: BinaryOp::Ne,
                l: h_next,
                r: zero,
                ty: U32,
            },
            bool_ty,
            NO_ORIGIN,
        );
        b.terminate(
            loop_hdr,
            RTerm::Switch {
                scrut: keep_going,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::new(loop_hdr, vec![h_next]),
            },
        );
        let z_exit = constant(&mut b, exit, 0);
        b.terminate(exit, RTerm::Return(Some(z_exit)));

        let mut func = finished(b);
        func.verify(tbl).expect("pre verify");
        let mut witnesses = WitnessBatch::new();
        let stats = run_with_interns_and_facts(&mut func, tbl, &interns, None, &mut witnesses);
        func.verify(tbl).expect("post verify");
        witnesses
            .check_with_interns(&func, tbl, Some(&interns), None)
            .expect("witnesses valid");
        assert_eq!(
            stats.asserts_removed, 1,
            "masked loop-carried IV `h` must eliminate `h < len`"
        );
    }

    // 2. Positive & Negative: `idx = x & ((1 << k) - 1)` guarded by `(1 << k) <= len` elides,
    //    while without `(1 << k) <= len` fails closed.
    for with_le_guard in [true, false] {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let body = b.block();
        let exit = b.block();
        let x = b.param(U32, NO_ORIGIN);
        let k = b.param(U32, NO_ORIGIN);
        let len = b.param(U32, NO_ORIGIN);
        let one = constant(&mut b, entry, 1);
        let n = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Shl,
                l: one,
                r: k,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let mask = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: n,
                r: one,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        if with_le_guard {
            let ok = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Le,
                    l: n,
                    r: len,
                    ty: U32,
                },
                bool_ty,
                NO_ORIGIN,
            );
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: ok,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
        } else {
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(body)));
        }
        let idx = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: x,
                r: mask,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let cond = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: idx,
                r: len,
                ty: U32,
            },
            bool_ty,
            NO_ORIGIN,
        );
        b.effect(
            body,
            OpKind::Assert {
                cond,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: len,
                    index: idx,
                },
                track_caller: CallerLocation::None,
            },
            NO_ORIGIN,
        );
        b.terminate(body, RTerm::Return(Some(idx)));
        let z_exit = constant(&mut b, exit, 0);
        b.terminate(exit, RTerm::Return(Some(z_exit)));

        let mut func = finished(b);
        func.verify(tbl).expect("pre verify");
        let mut witnesses = WitnessBatch::new();
        let stats = run_with_interns_and_facts(&mut func, tbl, &interns, None, &mut witnesses);
        func.verify(tbl).expect("post verify");
        witnesses
            .check_with_interns(&func, tbl, Some(&interns), None)
            .expect("witnesses valid");
        assert_eq!(
            stats.asserts_removed,
            u32::from(with_le_guard),
            "with_le_guard={with_le_guard} bitmask BCE mismatch"
        );
    }
}

#[test]
fn signed_and_unsigned_sub_add_overflow_flag_proofs_and_fail_closed() {
    const I32: TypeId = TypeId(20);
    const BOOL: TypeId = TypeId(21);
    const I32_OVF: TypeId = TypeId(22);
    const U32_OVF: TypeId = TypeId(23);

    let mut tbl = table();
    let sized = LayoutFacts::unknown(true);
    let mut i32_js = JsFacts::plain(I32);
    i32_js.shape = JsShape::Int(IntFacts {
        signed: true,
        width: IntWidth::W32,
    });
    tbl.insert(TypeDescriptor {
        id: I32,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: sized,
        js: i32_js,
    });
    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: sized,
        js: JsFacts::plain(BOOL),
    });
    tbl.insert(TypeDescriptor {
        id: I32_OVF,
        name: None,
        kind: TypeKind::Tuple(vec![I32, BOOL]),
        layout: sized,
        js: JsFacts::plain(I32_OVF),
    });
    tbl.insert(TypeDescriptor {
        id: U32_OVF,
        name: None,
        kind: TypeKind::Tuple(vec![U32, BOOL]),
        layout: sized,
        js: JsFacts::plain(U32_OVF),
    });

    // 1. Signed `a < b` folds BOTH `SubWithOverflow(b, 1).1` AND `AddWithOverflow(a, 1).1` to
    //    `false`, while unguarded fails closed (since `i32::MIN - 1` / `i32::MAX + 1` overflow).
    for guarded in [true, false] {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let body = b.block();
        let exit = b.block();
        let a = b.param(I32, NO_ORIGIN);
        let bv = b.param(I32, NO_ORIGIN);
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            I32,
            NO_ORIGIN,
        );
        if guarded {
            let lt = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: a,
                    r: bv,
                    ty: I32,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: lt,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
        } else {
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(body)));
        }
        let sub_pair = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::SubWithOverflow,
                l: bv,
                r: one,
                ty: I32,
            },
            I32_OVF,
            NO_ORIGIN,
        );
        let sub_ovf = b.op(
            body,
            OpKind::Field {
                base: sub_pair,
                variant: None,
                field: 1,
            },
            BOOL,
            NO_ORIGIN,
        );
        let add_pair = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::AddWithOverflow,
                l: a,
                r: one,
                ty: I32,
            },
            I32_OVF,
            NO_ORIGIN,
        );
        let add_ovf = b.op(
            body,
            OpKind::Field {
                base: add_pair,
                variant: None,
                field: 1,
            },
            BOOL,
            NO_ORIGIN,
        );
        let _both = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::BitOr,
                l: sub_ovf,
                r: add_ovf,
                ty: BOOL,
            },
            BOOL,
            NO_ORIGIN,
        );
        let z_body = constant(&mut b, body, 0);
        b.terminate(body, RTerm::Return(Some(z_body)));
        let z_exit = constant(&mut b, exit, 0);
        b.terminate(exit, RTerm::Return(Some(z_exit)));

        let mut func = finished(b);
        func.verify(&tbl).expect("pre verify signed ovf");
        let mut ws = WitnessBatch::new();
        let stats = run(&mut func, &tbl, &mut ws);
        func.verify(&tbl).expect("post verify signed ovf");
        ws.check(&func, &tbl).expect("witness valid");
        let is_const_false = |v: ValueId| {
            func.blocks[body].plain_ops.iter().any(|op| {
                op.result == Some(v)
                    && matches!(op.kind, OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
            })
        };
        assert_eq!(
            is_const_false(sub_ovf),
            guarded,
            "guarded={guarded}: SubWithOverflow(b, 1).1 fold mismatch (stats={stats:?})"
        );
        assert_eq!(
            is_const_false(add_ovf),
            guarded,
            "guarded={guarded}: AddWithOverflow(a, 1).1 fold mismatch (stats={stats:?})"
        );
    }

    // 2. Unsigned `a <= b` folds `SubWithOverflow(b, a).1` to `false`; unguarded fails closed.
    for guarded in [true, false] {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let body = b.block();
        let exit = b.block();
        let a = b.param(U32, NO_ORIGIN);
        let bv = b.param(U32, NO_ORIGIN);
        if guarded {
            let le = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Le,
                    l: a,
                    r: bv,
                    ty: U32,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: le,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
        } else {
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(body)));
        }
        let sub_pair = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::SubWithOverflow,
                l: bv,
                r: a,
                ty: U32,
            },
            U32_OVF,
            NO_ORIGIN,
        );
        let sub_ovf = b.op(
            body,
            OpKind::Field {
                base: sub_pair,
                variant: None,
                field: 1,
            },
            BOOL,
            NO_ORIGIN,
        );
        let z_body = constant(&mut b, body, 0);
        b.terminate(body, RTerm::Return(Some(z_body)));
        let z_exit = constant(&mut b, exit, 0);
        b.terminate(exit, RTerm::Return(Some(z_exit)));

        let mut func = finished(b);
        let mut ws = WitnessBatch::new();
        let _stats = run(&mut func, &tbl, &mut ws);
        ws.check(&func, &tbl).expect("witness valid");
        let folded = func.blocks[body].plain_ops.iter().any(|op| {
            op.result == Some(sub_ovf)
                && matches!(op.kind, OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
        });
        assert_eq!(
            folded, guarded,
            "unsigned SubWithOverflow(b, a).1 guarded={guarded}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "bundled signed and unsigned reverse range loop bounds-check positive and fail-closed negative tests"
)]
fn signed_and_unsigned_reverse_range_loop_bounds_checks_and_witnesses() {
    const I32: TypeId = TypeId(20);
    const BOOL: TypeId = TypeId(21);
    const I32_OVF: TypeId = TypeId(22);
    const U32_OVF: TypeId = TypeId(23);

    let mut tbl = table();
    let sized = LayoutFacts::unknown(true);
    let mut i32_js = JsFacts::plain(I32);
    i32_js.shape = JsShape::Int(IntFacts {
        signed: true,
        width: IntWidth::W32,
    });
    tbl.insert(TypeDescriptor {
        id: I32,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: sized,
        js: i32_js,
    });
    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: sized,
        js: JsFacts::plain(BOOL),
    });
    tbl.insert(TypeDescriptor {
        id: I32_OVF,
        name: None,
        kind: TypeKind::Tuple(vec![I32, BOOL]),
        layout: sized,
        js: JsFacts::plain(I32_OVF),
    });
    tbl.insert(TypeDescriptor {
        id: U32_OVF,
        name: None,
        kind: TypeKind::Tuple(vec![U32, BOOL]),
        layout: sized,
        js: JsFacts::plain(U32_OVF),
    });

    // 1. Signed reverse range loop `0 <= start <= j < end <= (len_u as i32)`:
    //    folds `j >= 0`, `j < (len_u as i32)`, `SubWithOverflow(p_end, 1).1 == false`, AND
    //    `(j as u32) < len_u == true`. Without `0 <= start`, fails closed on `j >= 0` & `(j as u32) < len_u`!
    for has_nonneg_start in [true, false] {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let pre = b.block();
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        let slice = b.param(REF_SLICE, NO_ORIGIN);
        let start = b.param(I32, NO_ORIGIN);
        let end = b.param(I32, NO_ORIGIN);
        let c0 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            I32,
            NO_ORIGIN,
        );
        let c1 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            I32,
            NO_ORIGIN,
        );
        let len_u = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE,
            },
            U32,
            NO_ORIGIN,
        );
        let len_s = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: len_u,
                from: U32,
                to: I32,
            },
            I32,
            NO_ORIGIN,
        );
        let end_le_len = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Le,
                l: end,
                r: len_s,
                ty: I32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: end_le_len,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(pre),
            },
        );
        if has_nonneg_start {
            let start_ge_0 = b.op(
                pre,
                OpKind::Binary {
                    op: BinaryOp::Ge,
                    l: start,
                    r: c0,
                    ty: I32,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                pre,
                RTerm::Switch {
                    scrut: start_ge_0,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::new(hdr, vec![end]),
                },
            );
        } else {
            b.terminate(pre, RTerm::Goto(BlockTarget::new(hdr, vec![end])));
        }
        let p_end = b.block_param(hdr, I32, NO_ORIGIN);
        let has_more = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: start,
                r: p_end,
                ty: I32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: has_more,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let dec_pair = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::SubWithOverflow,
                l: p_end,
                r: c1,
                ty: I32,
            },
            I32_OVF,
            NO_ORIGIN,
        );
        let j = b.op(
            body,
            OpKind::Field {
                base: dec_pair,
                variant: None,
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        let dec_ovf = b.op(
            body,
            OpKind::Field {
                base: dec_pair,
                variant: None,
                field: 1,
            },
            BOOL,
            NO_ORIGIN,
        );
        let j_ge_0 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Ge,
                l: j,
                r: c0,
                ty: I32,
            },
            BOOL,
            NO_ORIGIN,
        );
        let j_lt_len_s = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: j,
                r: len_s,
                ty: I32,
            },
            BOOL,
            NO_ORIGIN,
        );
        let j_u = b.op(
            body,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: j,
                from: I32,
                to: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let j_u_lt_len_u = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: j_u,
                r: len_u,
                ty: U32,
            },
            BOOL,
            NO_ORIGIN,
        );
        let _keep = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::BitOr,
                l: dec_ovf,
                r: j_ge_0,
                ty: BOOL,
            },
            BOOL,
            NO_ORIGIN,
        );
        let _keep2 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::BitOr,
                l: j_lt_len_s,
                r: j_u_lt_len_u,
                ty: BOOL,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![j])));
        let z_exit = constant(&mut b, exit, 0);
        b.terminate(exit, RTerm::Return(Some(z_exit)));

        let mut func = finished(b);
        func.verify(&tbl).expect("pre verify signed rev loop");
        let mut ws = WitnessBatch::new();
        let _stats = run(&mut func, &tbl, &mut ws);
        func.verify(&tbl).expect("post verify signed rev loop");
        ws.check(&func, &tbl).expect("witness valid");
        let const_bool = |v: ValueId| -> Option<bool> {
            func.blocks[body].plain_ops.iter().find_map(|op| {
                (op.result == Some(v)).then_some(match op.kind {
                    OpKind::Const(ConstTree::Scalar { bits: 0, .. }) => Some(false),
                    OpKind::Const(ConstTree::Scalar { bits: 1, .. }) => Some(true),
                    _ => None,
                })?
            })
        };
        // `start < p_end` ALWAYS proves `p_end - 1` doesn't underflow and `j < len_s`!
        assert_eq!(
            const_bool(dec_ovf),
            Some(false),
            "p_end - 1 cannot underflow"
        );
        assert_eq!(
            const_bool(j_lt_len_s),
            Some(true),
            "j < len_s must fold to true"
        );
        // `j >= 0` and `(j as u32) < len_u` hold ONLY when `0 <= start`!
        assert_eq!(
            const_bool(j_ge_0),
            has_nonneg_start.then_some(true),
            "j >= 0 mismatch for has_nonneg_start={has_nonneg_start}"
        );
        assert_eq!(
            const_bool(j_u_lt_len_u),
            has_nonneg_start.then_some(true),
            "(j as u32) < len_u mismatch for has_nonneg_start={has_nonneg_start}"
        );
    }

    // 2. Unsigned reverse range loop `for j in (start..end).rev()` using `SubWithOverflow(p_end, 1).0`:
    //    eliminates `BoundsCheck(j < len)` with verified `DownwardLoop` witness when `end <= len`,
    //    and fails closed without `end <= len`.
    for has_end_le_len in [true, false] {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let pre = b.block();
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        let slice = b.param(REF_SLICE, NO_ORIGIN);
        let start = b.param(U32, NO_ORIGIN);
        let end = b.param(U32, NO_ORIGIN);
        let c1 = constant(&mut b, entry, 1);
        let len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE,
            },
            U32,
            NO_ORIGIN,
        );
        if has_end_le_len {
            let ok = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Le,
                    l: end,
                    r: len,
                    ty: U32,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: ok,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(pre),
                },
            );
        } else {
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(pre)));
        }
        b.terminate(pre, RTerm::Goto(BlockTarget::new(hdr, vec![end])));
        let p_end = b.block_param(hdr, U32, NO_ORIGIN);
        let has_more = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: start,
                r: p_end,
                ty: U32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: has_more,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let dec_pair = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::SubWithOverflow,
                l: p_end,
                r: c1,
                ty: U32,
            },
            U32_OVF,
            NO_ORIGIN,
        );
        let j = b.op(
            body,
            OpKind::Field {
                base: dec_pair,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        let cond = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: j,
                r: len,
                ty: U32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.effect(
            body,
            OpKind::Assert {
                cond,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: len,
                    index: j,
                },
                track_caller: CallerLocation::None,
            },
            NO_ORIGIN,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![j])));
        let z_exit = constant(&mut b, exit, 0);
        b.terminate(exit, RTerm::Return(Some(z_exit)));

        let mut func = finished(b);
        func.verify(&tbl).expect("pre verify unsigned rev loop");
        let mut ws = WitnessBatch::new();
        let stats = run(&mut func, &tbl, &mut ws);
        func.verify(&tbl).expect("post verify unsigned rev loop");
        ws.check(&func, &tbl).expect("DownwardLoop witness valid");
        assert_eq!(
            stats.asserts_removed,
            u32::from(has_end_le_len),
            "unsigned SubWithOverflow reverse range BCE mismatch for has_end_le_len={has_end_le_len}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies disjoint ElemPtr/CellStore BCE preservation across loops, VecAsMutSlice, and chains alongside fail-closed soundness checks"
)]
fn disjoint_elem_write_preserves_slice_and_vec_len_across_loop_and_chains() {
    let mut tbl = table();
    const BOOL: TypeId = TypeId(200);
    const REF_MUT_SLICE: TypeId = TypeId(201);
    const REF_MUT_U8: TypeId = TypeId(202);
    const RAW_MUT_U8: TypeId = TypeId(203);
    const VEC_U8: TypeId = TypeId(204);
    const REF_MUT_VEC_U8: TypeId = TypeId(205);
    let sized = LayoutFacts::unknown(true);

    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: sized,
        js: JsFacts::plain(BOOL),
    });
    {
        let mut js = JsFacts::plain(REF_MUT_SLICE);
        js.shape = JsShape::Pointer(PointerForm::FatSlice);
        tbl.insert(TypeDescriptor {
            id: REF_MUT_SLICE,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE,
                mutable: true,
            },
            layout: sized,
            js,
        });
    }
    {
        let mut js = JsFacts::plain(REF_MUT_U8);
        js.shape = JsShape::Pointer(PointerForm::Slot);
        tbl.insert(TypeDescriptor {
            id: REF_MUT_U8,
            name: None,
            kind: TypeKind::Reference {
                pointee: U8,
                mutable: true,
            },
            layout: sized,
            js,
        });
    }
    {
        let mut js = JsFacts::plain(RAW_MUT_U8);
        js.shape = JsShape::Pointer(PointerForm::Slot);
        tbl.insert(TypeDescriptor {
            id: RAW_MUT_U8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U8,
                mutable: true,
            },
            layout: sized,
            js,
        });
    }
    {
        let mut js = JsFacts::plain(VEC_U8);
        js.is_indirect = true;
        js.needs_clone = true;
        tbl.insert(TypeDescriptor {
            id: VEC_U8,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 500,
                },
                args: vec![U8],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: crate::jir::types::AdtKind::Struct {
                    name: StrId(1),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: sized,
            js,
        });
    }
    {
        let mut js = JsFacts::plain(REF_MUT_VEC_U8);
        js.shape = JsShape::Pointer(PointerForm::Thin);
        tbl.insert(TypeDescriptor {
            id: REF_MUT_VEC_U8,
            name: None,
            kind: TypeKind::Reference {
                pointee: VEC_U8,
                mutable: true,
            },
            layout: sized,
            js,
        });
    }

    let emit_cmp = |b: &mut FuncBuilder, blk: RBlockId, op: BinaryOp, l: ValueId, r: ValueId| {
        b.op(blk, OpKind::Binary { op, l, r, ty: U32 }, BOOL, NO_ORIGIN)
    };
    let emit_assert = |b: &mut FuncBuilder, blk: RBlockId, idx: ValueId, len: ValueId| {
        let cond = emit_cmp(b, blk, BinaryOp::Lt, idx, len);
        b.effect(
            blk,
            OpKind::Assert {
                cond,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: len,
                    index: idx,
                },
                track_caller: CallerLocation::None,
            },
            NO_ORIGIN,
        );
    };

    // --- Part 1: Loop writing `arr[i] = 42u8` + unrelated non-escaped `CellStore` ---
    // Tests both direct `arr` length preservation AND chained `len(arr) <= len(other)` preservation
    // across the loop backedge (`lhs_reread` in `try_direct_guard` / `try_intermediate_guard`)!
    #[derive(Clone, Copy)]
    enum LoopEffect {
        ElemWriteAndScratchCell,
        UnknownCall,
        RawViewWrite,
    }
    for (label, mode, expected_removed) in [
        (
            "safe ElemPtr write + non-escaped CellStore",
            LoopEffect::ElemWriteAndScratchCell,
            2u32,
        ),
        ("unknown call", LoopEffect::UnknownCall, 0u32),
        ("RawView write", LoopEffect::RawViewWrite, 0u32),
    ] {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let prehdr = b.block();
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        let arr = b.param(REF_MUT_SLICE, NO_ORIGIN);
        let other = b.param(REF_SLICE, NO_ORIGIN);
        let scratch = b.cell(U32, false, NO_ORIGIN);
        b.effect(entry, OpKind::CellAlloc(scratch), NO_ORIGIN);

        let c0 = constant(&mut b, entry, 0);
        let c1 = constant(&mut b, entry, 1);
        let len_a0 = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: arr,
                ty: REF_MUT_SLICE,
            },
            U32,
            NO_ORIGIN,
        );
        let len_b0 = metadata(&mut b, entry, other);
        let le_guard = emit_cmp(&mut b, entry, BinaryOp::Le, len_a0, len_b0);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: le_guard,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(prehdr),
            },
        );
        b.terminate(prehdr, RTerm::Goto(BlockTarget::new(hdr, vec![c0])));

        let i = b.block_param(hdr, U32, NO_ORIGIN);
        let len_a1 = b.op(
            hdr,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: arr,
                ty: REF_MUT_SLICE,
            },
            U32,
            NO_ORIGIN,
        );
        let lt_guard = emit_cmp(&mut b, hdr, BinaryOp::Lt, i, len_a1);
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: lt_guard,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );

        let v42 = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 42,
                width: IntWidth::W8,
            }),
            U8,
            NO_ORIGIN,
        );
        match mode {
            LoopEffect::ElemWriteAndScratchCell => {
                let elem_ptr = b.op(
                    body,
                    OpKind::BorrowView {
                        root: Root::Value(arr),
                        path: vec![Proj::Deref, Proj::Index(i)],
                        mutable: true,
                    },
                    REF_MUT_U8,
                    NO_ORIGIN,
                );
                b.effect(
                    body,
                    OpKind::StoreThrough {
                        ptr: elem_ptr,
                        v: v42,
                    },
                    NO_ORIGIN,
                );
                b.effect(
                    body,
                    OpKind::CellStore {
                        cell: scratch,
                        v: i,
                    },
                    NO_ORIGIN,
                );
            }
            LoopEffect::UnknownCall => effect_call(&mut b, body),
            LoopEffect::RawViewWrite => {
                let raw_ptr = b.op(
                    body,
                    OpKind::RawView {
                        root: Root::Value(arr),
                        path: vec![Proj::Deref, Proj::Index(i)],
                        mutable: true,
                    },
                    RAW_MUT_U8,
                    NO_ORIGIN,
                );
                b.effect(
                    body,
                    OpKind::StoreThrough {
                        ptr: raw_ptr,
                        v: v42,
                    },
                    NO_ORIGIN,
                );
            }
        }
        let len_a2 = b.op(
            body,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: arr,
                ty: REF_MUT_SLICE,
            },
            U32,
            NO_ORIGIN,
        );
        let len_b2 = metadata(&mut b, body, other);
        emit_assert(&mut b, body, i, len_a2);
        emit_assert(&mut b, body, i, len_b2);
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: c1,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![next_i])));
        b.terminate(exit, RTerm::Return(Some(c0)));

        let mut func = finished(b);
        func.verify(&tbl).expect("pre verify loop BCE fixture");
        let mut ws = WitnessBatch::new();
        let stats = run(&mut func, &tbl, &mut ws);
        func.verify(&tbl).expect("post verify loop BCE fixture");
        ws.check(&func, &tbl)
            .expect("loop BCE witnesses must verify");
        assert_eq!(
            stats.asserts_removed, expected_removed,
            "loop BCE mismatch for {label}"
        );
    }

    // --- Part 2: `Vec<u8>` via `NativeVecAsMutSlice` + `ElemPtr` write vs `NativeVecPop` / call ---
    #[derive(Clone, Copy)]
    enum VecEffect {
        ElemWriteAndScratchCell,
        VecPop,
        UnknownCall,
        RawViewWrite,
    }
    let mk_std_call = |std_op: StandardOperation, args: Vec<ValueId>| OpKind::Call {
        callee: RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 600,
                },
                instantiation: 0,
            },
            link_name: StrId(0),
        },
        args,
        track_caller: CallerLocation::None,
        semantic: CallSemantic::Standard(std_op),
    };
    for (label, mode, expected_removed) in [
        (
            "Vec ElemPtr write + non-escaped CellStore",
            VecEffect::ElemWriteAndScratchCell,
            1u32,
        ),
        ("Vec::pop", VecEffect::VecPop, 0u32),
        ("unknown call", VecEffect::UnknownCall, 0u32),
        ("RawView write on Vec slice", VecEffect::RawViewWrite, 0u32),
    ] {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let body = b.block();
        let exit = b.block();
        let vec_ref = b.param(REF_MUT_VEC_U8, NO_ORIGIN);
        let idx = b.param(U32, NO_ORIGIN);
        let scratch = b.cell(U32, false, NO_ORIGIN);
        b.effect(entry, OpKind::CellAlloc(scratch), NO_ORIGIN);

        let s1 = b.op(
            entry,
            mk_std_call(StandardOperation::NativeVecAsMutSlice, vec![vec_ref]),
            REF_MUT_SLICE,
            NO_ORIGIN,
        );
        let len1 = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s1,
                ty: REF_MUT_SLICE,
            },
            U32,
            NO_ORIGIN,
        );
        let guard = emit_cmp(&mut b, entry, BinaryOp::Lt, idx, len1);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: guard,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );

        let v7 = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W8,
            }),
            U8,
            NO_ORIGIN,
        );
        match mode {
            VecEffect::ElemWriteAndScratchCell => {
                let elem_ptr = b.op(
                    body,
                    OpKind::BorrowView {
                        root: Root::Value(s1),
                        path: vec![Proj::Deref, Proj::Index(idx)],
                        mutable: true,
                    },
                    REF_MUT_U8,
                    NO_ORIGIN,
                );
                b.effect(
                    body,
                    OpKind::StoreThrough {
                        ptr: elem_ptr,
                        v: v7,
                    },
                    NO_ORIGIN,
                );
                b.effect(
                    body,
                    OpKind::CellStore {
                        cell: scratch,
                        v: idx,
                    },
                    NO_ORIGIN,
                );
            }
            VecEffect::VecPop => {
                b.effect(
                    body,
                    mk_std_call(StandardOperation::NativeVecPop, vec![vec_ref]),
                    NO_ORIGIN,
                );
            }
            VecEffect::UnknownCall => effect_call(&mut b, body),
            VecEffect::RawViewWrite => {
                let raw_ptr = b.op(
                    body,
                    OpKind::RawView {
                        root: Root::Value(s1),
                        path: vec![Proj::Deref, Proj::Index(idx)],
                        mutable: true,
                    },
                    RAW_MUT_U8,
                    NO_ORIGIN,
                );
                b.effect(
                    body,
                    OpKind::StoreThrough {
                        ptr: raw_ptr,
                        v: v7,
                    },
                    NO_ORIGIN,
                );
            }
        }
        let s2 = b.op(
            body,
            mk_std_call(StandardOperation::NativeVecAsMutSlice, vec![vec_ref]),
            REF_MUT_SLICE,
            NO_ORIGIN,
        );
        let len2 = b.op(
            body,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s2,
                ty: REF_MUT_SLICE,
            },
            U32,
            NO_ORIGIN,
        );
        emit_assert(&mut b, body, idx, len2);
        b.terminate(body, RTerm::Return(Some(idx)));
        b.terminate(exit, RTerm::Return(Some(len1)));

        let mut func = finished(b);
        func.verify(&tbl).expect("pre verify Vec BCE fixture");
        let mut ws = WitnessBatch::new();
        let stats = run(&mut func, &tbl, &mut ws);
        func.verify(&tbl).expect("post verify Vec BCE fixture");
        ws.check(&func, &tbl).expect("Vec BCE witness must verify");
        assert_eq!(
            stats.asserts_removed, expected_removed,
            "Vec BCE mismatch for {label}"
        );
    }

    // --- Part 3: Fail-closed soundness — `Vec::push` MUST invalidate LHS `len(v) <= len(other)` ---
    {
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let mid = b.block();
        let body = b.block();
        let exit = b.block();
        let vec_ref = b.param(REF_MUT_VEC_U8, NO_ORIGIN);
        let other = b.param(REF_SLICE, NO_ORIGIN);
        let idx = b.param(U32, NO_ORIGIN);

        let len_v0 = b.op(
            entry,
            mk_std_call(StandardOperation::VecLen, vec![vec_ref]),
            U32,
            NO_ORIGIN,
        );
        let len_b0 = metadata(&mut b, entry, other);
        let le_guard = emit_cmp(&mut b, entry, BinaryOp::Le, len_v0, len_b0);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: le_guard,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(mid),
            },
        );
        let v9 = b.op(
            mid,
            OpKind::Const(ConstTree::Scalar {
                bits: 9,
                width: IntWidth::W8,
            }),
            U8,
            NO_ORIGIN,
        );
        // Pushing grows `vec_ref`, invalidating `len_v1 <= len_b0`!
        b.effect(
            mid,
            mk_std_call(StandardOperation::NativeVecPush, vec![vec_ref, v9]),
            NO_ORIGIN,
        );
        let len_v1 = b.op(
            mid,
            mk_std_call(StandardOperation::VecLen, vec![vec_ref]),
            U32,
            NO_ORIGIN,
        );
        let lt_guard = emit_cmp(&mut b, mid, BinaryOp::Lt, idx, len_v1);
        b.terminate(
            mid,
            RTerm::Switch {
                scrut: lt_guard,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let len_b1 = metadata(&mut b, body, other);
        emit_assert(&mut b, body, idx, len_b1);
        b.terminate(body, RTerm::Return(Some(idx)));
        b.terminate(exit, RTerm::Return(Some(len_b0)));

        let mut func = finished(b);
        func.verify(&tbl).expect("pre verify Vec::push LHS fixture");
        let mut ws = WitnessBatch::new();
        let stats = run(&mut func, &tbl, &mut ws);
        func.verify(&tbl)
            .expect("post verify Vec::push LHS fixture");
        assert_eq!(
            stats.asserts_removed, 0,
            "Vec::push between len(v) <= len(other) and i < len(v) MUST NOT elide bounds check on other"
        );
    }
}

#[test]
fn downward_loop_rejects_unbounded_backedge_through_single_pred_block_param() {
    let mut tbl = table();
    const BOOL: TypeId = TypeId(250);
    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::unknown(true),
        js: JsFacts::plain(BOOL),
    });

    // Regression: when a loop backedge routes an unbounded value `bad` through a
    // single-predecessor block parameter `join(p)`, GVN canonicalizes `canon[p] = bad`.
    // `compute_downward_bounds` must mark `p` (never `canon[p] = bad`) as visited when
    // unwinding `join`, or `bad` will be skipped without verification and unsoundly elide
    // the bounds check `idx < len`.
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let non_empty = b.block();
    let hdr = b.block();
    let body = b.block();
    let join = b.block();
    let exit = b.block();

    let slice = b.param(REF_SLICE, NO_ORIGIN);
    let cond = b.param(BOOL, NO_ORIGIN);
    let bad = b.param(U32, NO_ORIGIN);
    let len = metadata(&mut b, entry, slice);
    let c0 = constant(&mut b, entry, 0);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: len,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(non_empty),
        },
    );
    b.terminate(non_empty, RTerm::Goto(BlockTarget::new(hdr, vec![c0])));

    let idx = b.block_param(hdr, U32, NO_ORIGIN);
    b.terminate(
        hdr,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(body),
        },
    );

    let lt = b.op(
        body,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: idx,
            r: len,
            ty: U32,
        },
        BOOL,
        NO_ORIGIN,
    );
    b.effect(
        body,
        OpKind::Assert {
            cond: lt,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: len,
                index: idx,
            },
            track_caller: CallerLocation::None,
        },
        NO_ORIGIN,
    );
    b.terminate(body, RTerm::Goto(BlockTarget::new(join, vec![bad])));

    let forwarded = b.block_param(join, U32, NO_ORIGIN);
    b.terminate(join, RTerm::Goto(BlockTarget::new(hdr, vec![forwarded])));
    b.terminate(exit, RTerm::Return(Some(c0)));

    let mut func = finished(b);
    func.verify(&tbl).expect("pre verify");
    let mut ws = WitnessBatch::new();
    let stats = run(&mut func, &tbl, &mut ws);
    func.verify(&tbl).expect("post verify");
    ws.check(&func, &tbl).expect("witnesses valid");
    assert_eq!(
        stats.asserts_removed, 0,
        "unbounded backedge through a 1-pred block param must NOT elide bounds check"
    );
}

#[test]
fn infeasible_dead_loop_does_not_emit_unverifiable_numeric_witness_and_allows_switch_fold() {
    let mut tbl = table();
    const BOOL: TypeId = TypeId(251);
    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::unknown(true),
        js: JsFacts::plain(BOOL),
    });

    // Regression (`minisearch` cfg#1): a dead outer loop guarded by `0 > p1` (where `zero = x - x`)
    // contains an inner counted loop `i = 0; while i < len { assert(i < len); i += 1 }`.
    // In Round 0 `p1` is bottom so `i` gets `[0, 0]`, then in Round 1 `0 > p1` makes the inner
    // backedge infeasible, leaving `i` at `[0, 0]`. `prove()` must fail closed on infeasible
    // blocks so it neither emits an unverifiable `Numeric(0, 1)` witness nor blocks Phase 2 from
    // folding the dead `0 > p1` switch to `Goto(exit)`. Meanwhile a reachable sibling loop still
    // eliminates its bounds check cleanly.
    let mut b = builder();
    let entry = FuncBuilder::ENTRY;
    let live_hdr = b.block();
    let live_body = b.block();
    let dead_outer_hdr = b.block();
    let dead_inner_pre = b.block();
    let dead_inner_hdr = b.block();
    let dead_inner_body = b.block();
    let dead_outer_latch = b.block();
    let exit = b.block();

    let x = b.param(U32, NO_ORIGIN);
    let slice = b.param(REF_SLICE, NO_ORIGIN);
    let len = metadata(&mut b, entry, slice);
    let c0 = constant(&mut b, entry, 0);
    let c1 = constant(&mut b, entry, 1);
    let zero = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Sub,
            l: x,
            r: x,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b.terminate(entry, RTerm::Goto(BlockTarget::new(live_hdr, vec![c0])));

    // Reachable sibling loop: bounds check MUST still elide and verify.
    let live_i = b.block_param(live_hdr, U32, NO_ORIGIN);
    let p1 = b.block_param(dead_outer_hdr, U32, NO_ORIGIN);
    let live_cond = b.op(
        live_hdr,
        OpKind::Binary {
            op: BinaryOp::Gt,
            l: len,
            r: live_i,
            ty: U32,
        },
        BOOL,
        NO_ORIGIN,
    );
    b.terminate(
        live_hdr,
        RTerm::Switch {
            scrut: live_cond,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::new(
                0,
                BlockTarget::new(dead_outer_hdr, vec![c0]),
            )],
            default: BlockTarget::bare(live_body),
        },
    );
    let live_chk = b.op(
        live_body,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: live_i,
            r: len,
            ty: U32,
        },
        BOOL,
        NO_ORIGIN,
    );
    b.effect(
        live_body,
        OpKind::Assert {
            cond: live_chk,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: len,
                index: live_i,
            },
            track_caller: CallerLocation::None,
        },
        NO_ORIGIN,
    );
    let live_next = b.op(
        live_body,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: live_i,
            r: c1,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b.terminate(
        live_body,
        RTerm::Goto(BlockTarget::new(live_hdr, vec![live_next])),
    );

    // Dead outer loop: `zero > p1` (`0 > p1`) is always false.
    let dead_cond = b.op(
        dead_outer_hdr,
        OpKind::Binary {
            op: BinaryOp::Gt,
            l: zero,
            r: p1,
            ty: U32,
        },
        BOOL,
        NO_ORIGIN,
    );
    b.terminate(
        dead_outer_hdr,
        RTerm::Switch {
            scrut: dead_cond,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(dead_inner_pre),
        },
    );
    b.terminate(
        dead_inner_pre,
        RTerm::Goto(BlockTarget::new(dead_inner_hdr, vec![c0])),
    );

    let dead_i = b.block_param(dead_inner_hdr, U32, NO_ORIGIN);
    let dead_inner_cond = b.op(
        dead_inner_hdr,
        OpKind::Binary {
            op: BinaryOp::Gt,
            l: len,
            r: dead_i,
            ty: U32,
        },
        BOOL,
        NO_ORIGIN,
    );
    b.terminate(
        dead_inner_hdr,
        RTerm::Switch {
            scrut: dead_inner_cond,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, dead_outer_latch)],
            default: BlockTarget::bare(dead_inner_body),
        },
    );
    let dead_chk = b.op(
        dead_inner_body,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: dead_i,
            r: len,
            ty: U32,
        },
        BOOL,
        NO_ORIGIN,
    );
    b.effect(
        dead_inner_body,
        OpKind::Assert {
            cond: dead_chk,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: len,
                index: dead_i,
            },
            track_caller: CallerLocation::None,
        },
        NO_ORIGIN,
    );
    let dead_i_next = b.op(
        dead_inner_body,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: dead_i,
            r: c1,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b.terminate(
        dead_inner_body,
        RTerm::Goto(BlockTarget::new(dead_inner_hdr, vec![dead_i_next])),
    );
    let p1_next = b.op(
        dead_outer_latch,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: p1,
            r: c1,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b.terminate(
        dead_outer_latch,
        RTerm::Goto(BlockTarget::new(dead_outer_hdr, vec![p1_next])),
    );
    b.terminate(exit, RTerm::Return(Some(c0)));

    let mut func = finished(b);
    func.verify(&tbl).expect("pre verify");
    let mut ws = WitnessBatch::new();
    let stats = run(&mut func, &tbl, &mut ws);
    func.verify(&tbl).expect("post verify");
    ws.check(&func, &tbl)
        .expect("strict witness check must pass with zero failures");
    assert_eq!(
        stats.asserts_removed, 1,
        "only the reachable sibling loop bounds check should be eliminated (not the dead loop)"
    );
    assert!(
        matches!(&func.blocks[dead_outer_hdr].term, RTerm::Goto(t) if t.block == exit),
        "skipping dead-block BCE must allow Phase 2 to fold the infeasible `0 > p1` switch to Goto(exit)"
    );
}
