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
use crate::jir::types::{IntFacts, JsFacts, LayoutFacts, PointerForm, TypeDescriptor};
use crate::jir::{OriginId, StrId};

const U32: TypeId = TypeId(1);
const U8: TypeId = TypeId(2);
const SLICE: TypeId = TypeId(3);
const REF_SLICE: TypeId = TypeId(4);
const NO_ORIGIN: OriginId = OriginId(0);

/// `u32`, `u8`, `[u8]` and `&[u8]`: enough for a bounds check over a slice.
fn table() -> TypeTable {
    let mut table = TypeTable::new();
    let js = |int: Option<IntFacts>, peeled: TypeId| JsFacts {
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
    let unsigned = |bits: u32| {
        Some(IntFacts {
            signed: false,
            width: mires_object::jir::types::IntWidth::from_bits(bits).unwrap(),
        })
    };
    let sized = LayoutFacts::unknown(true);
    table.insert(TypeDescriptor {
        id: U32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: sized,
        js: js(unsigned(32), U32),
    });
    table.insert(TypeDescriptor {
        id: U8,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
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
    slice_ref.pointer_form = Some(PointerForm::FatSlice);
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
            bytes: 4,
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
    let mut witnesses = Vec::new();

    assert_eq!(run(&mut func, &table(), &mut witnesses).asserts_removed, 1);
    assert_eq!(asserts(&func), 0);
    assert!(matches!(
        witnesses.as_slice(),
        [Witness::BoundsRemoved {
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

    assert_eq!(run(&mut func, &table(), &mut Vec::new()).asserts_removed, 1);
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

    assert_eq!(run(&mut func, &table(), &mut Vec::new()).asserts_removed, 1);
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
    let mut witnesses = Vec::new();

    assert_eq!(run(&mut func, &table(), &mut witnesses).asserts_removed, 1);
    assert_eq!(asserts(&func), 0);
    assert!(matches!(
        witnesses.as_slice(),
        [Witness::BoundsRemoved {
            fact: BoundsFact::Numeric(bound),
            ..
        }] if bound.index_hi() == 7 && bound.length_lo() == 8
    ));
    super::super::witness::check_all(&witnesses, &func, &table()).expect("witness checks");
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
fn guarded(effectful: bool) -> (Func, Vec<Witness>, u32) {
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
    let mut witnesses = Vec::new();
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
        witnesses.as_slice(),
        [Witness::BoundsRemoved {
            fact: BoundsFact::Dominating {
                offset_index: 0,
                offset_fact: 0,
                strict: true,
                ..
            },
            ..
        }]
    ));
    super::super::witness::check_all(&witnesses, &func, &table()).expect("witness checks");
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
    for witness in &mut witnesses {
        if let Witness::BoundsRemoved { fact, .. } = witness {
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
    assert!(super::super::witness::check_all(&witnesses, &func, &table()).is_err());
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
    let mut witnesses = Vec::new();

    assert_eq!(run(&mut func, &table(), &mut witnesses).asserts_removed, 2);
    assert_eq!(asserts(&func), 1, "the k = 2 assert stays");
    super::super::witness::check_all(&witnesses, &func, &table()).expect("witness checks");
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

    assert_eq!(run(&mut func, &table(), &mut Vec::new()).asserts_removed, 0);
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
    let mut witnesses = Vec::new();

    assert_eq!(run(&mut func, &table(), &mut witnesses).asserts_removed, 1);
    assert_eq!(asserts(&func), 0);
    super::super::witness::check_all(&witnesses, &func, &table()).expect("witness checks");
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

    assert_eq!(run(&mut func, &table(), &mut Vec::new()).asserts_removed, 1);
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

    assert_eq!(run(&mut func, &table(), &mut Vec::new()).asserts_removed, 0);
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
    let mut witnesses = Vec::new();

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
    super::super::witness::check_all(&witnesses, &func, &table()).expect("witness checks");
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
    let mut witnesses = Vec::new();

    assert_eq!(run(&mut func, &table(), &mut witnesses).asserts_removed, 4);
    assert_eq!(asserts(&func), 1, "16 < len is not implied by 15 < len");
    super::super::witness::check_all(&witnesses, &func, &table()).expect("witness checks");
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
        let mut witnesses = Vec::new();

        assert_eq!(run(&mut func, &table(), &mut witnesses).asserts_removed, 2);
        assert_eq!(asserts(&func), 1, "16 < len stays");
        super::super::witness::check_all(&witnesses, &func, &table()).expect("witness checks");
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
    let mut witnesses = Vec::new();

    assert_eq!(run(&mut func, &table(), &mut witnesses).asserts_removed, 2);
    assert_eq!(asserts(&func), 1);
    super::super::witness::check_all(&witnesses, &func, &table()).expect("witness checks");
}

fn str_and_raw_table() -> (TypeTable, TypeId, TypeId, TypeId) {
    const RAW_U8: TypeId = TypeId(5);
    const STR: TypeId = TypeId(6);
    const REF_STR: TypeId = TypeId(7);

    let mut tbl = table();
    let make = |id, kind, pointer_form| TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::unknown(id != STR),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form,
            byte_element: false,
            fields: Vec::new(),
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
        let mut witnesses = Vec::new();
        let res = run_with_interns_and_facts(&mut func, &tbl, &interns, None, &mut witnesses);
        assert_eq!(res.asserts_removed, 1, "15 < 16 eliminated, 16 < 16 kept");
        assert_eq!(asserts(&func), 1);
        super::super::witness::check_all(&witnesses, &func, &tbl).expect("witness checks");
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
        let mut witnesses = Vec::new();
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
        let mut witnesses = Vec::new();
        let res = run_with_interns_and_facts(&mut func, &tbl, &interns, None, &mut witnesses);
        assert_eq!(
            res.asserts_removed, 2,
            "both i + 40 < 50 asserts should fold"
        );
        assert_eq!(asserts(&func), 0);
        super::super::witness::check_all(&witnesses, &func, &tbl).expect("witness checks");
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
        let mut witnesses = Vec::new();
        let res = run_with_interns_and_facts(&mut func, &tbl, &interns, None, &mut witnesses);
        assert_eq!(
            res.asserts_removed, 2,
            "p - 7 < len and p - 16 < len must be eliminated from p - 2 < len"
        );
        assert_eq!(asserts(&func), 1);
        super::super::witness::check_all(&witnesses, &func, &tbl).expect("witness checks");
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
            int: Some(IntFacts {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: USIZE,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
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
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: REF_MUT_U32,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: Some(PointerForm::Slot),
            byte_element: false,
            fields: Vec::new(),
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
    let mut witnesses = Vec::new();

    assert_eq!(run(&mut func, &tbl, &mut witnesses).asserts_removed, 1);
    assert_eq!(asserts(&func), 1);
    super::super::witness::check_all(&witnesses, &func, &tbl).expect("witness checks");
}

#[test]
fn bitmask_one_shl_exact_alloc_len_eliminates_and_adversarial_cases_keep() {
    use crate::jir::types::{AllocatorIdentity, RepresentationCandidate};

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
            kind: mires_object::jir::types::AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: Vec::new(),
            },
            meta: mires_object::jir::types::AdtMeta {
                candidate: RepresentationCandidate::Vec,
                allocator: AllocatorIdentity::Global,
                ..Default::default()
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: true,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: VEC_U8,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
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
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: REF_VEC_U8,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: Some(PointerForm::Thin),
            byte_element: false,
            fields: Vec::new(),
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
        let mut witnesses = Vec::new();
        assert_eq!(run(&mut func, &tbl, &mut witnesses).asserts_removed, 1);
        assert_eq!(asserts(&func), 0);
        assert!(matches!(
            witnesses.as_slice(),
            [Witness::BoundsRemoved {
                fact: BoundsFact::Bitmask { .. },
                ..
            }]
        ));
        super::super::witness::check_all(&witnesses, &func, &tbl).expect("witness checks");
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
        assert_eq!(run(&mut func, &tbl, &mut Vec::new()).asserts_removed, 0);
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
        assert_eq!(run(&mut func, &tbl, &mut Vec::new()).asserts_removed, 0);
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
    let mk_js = |peeled, pf| JsFacts {
        int: None,
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled,
        unsized_tail: None,
        enum_repr: None,
        pointer_form: pf,
        byte_element: false,
        fields: Vec::new(),
    };
    tbl.insert(TypeDescriptor {
        id: NODE_TY,
        name: None,
        kind: TypeKind::Adt {
            def: NODE_DEF,
            args: Vec::new(),
            kind: mires_object::jir::types::AdtKind::Struct {
                name: StrId(0),
                fields: vec![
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
                ],
            },
            meta: mires_object::jir::types::AdtMeta::default(),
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
    let mut witnesses = Vec::new();
    let res = run_with_facts(&mut func, &tbl, &facts, &mut witnesses);
    assert_eq!(
        res.asserts_removed, 2,
        "AlwaysValid and guarded ValidOrSentinel removed; unguarded ValidOrSentinel stays"
    );
    assert_eq!(asserts(&func), 1);
    super::super::witness::check_all_with_context(&witnesses, &func, &tbl, Some(&facts))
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
    let mut witnesses = Vec::new();
    let res = run(&mut func, &tbl, &mut witnesses);
    assert_eq!(
        res.asserts_removed, 2,
        "both the pre-loop redundant assert and the downward-loop assert should be removed"
    );
    assert_eq!(asserts(&func), 0);
    super::super::witness::check_all(&witnesses, &func, &tbl)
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
            let range = super::run(&mut after, table, &mut Vec::new());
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
    let mk_js = |peeled, pf| JsFacts {
        int: None,
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled,
        unsized_tail: None,
        enum_repr: None,
        pointer_form: pf,
        byte_element: false,
        fields: Vec::new(),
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
            kind: mires_object::jir::types::AdtKind::Struct {
                name: StrId(0),
                fields: node_fields.clone(),
            },
            meta: mires_object::jir::types::AdtMeta::default(),
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            fields: node_fields,
            ..mk_js(NODE_TY, None)
        },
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
    let mut witnesses = Vec::new();
    let res = run_with_facts(&mut after, &interns.types, &facts, &mut witnesses);
    assert_eq!(res.asserts_removed, 2, "both arena bounds checks removed");
    super::super::witness::check_all_with_interns(
        &witnesses,
        &after,
        &interns.types,
        Some(&interns),
        Some(&facts),
    )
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
    let mut witnesses = Vec::new();
    let stats = run(&mut func, &tbl, &mut witnesses);
    assert_eq!(stats.asserts_removed, 1);
    assert_eq!(asserts(&func), 1);
    assert!(matches!(
        witnesses.as_slice(),
        [Witness::BoundsRemoved {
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
    super::super::witness::check_all(&witnesses, &func, &tbl)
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
        int,
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled: id,
        unsized_tail: None,
        enum_repr: None,
        pointer_form: None,
        byte_element: false,
        fields: Vec::new(),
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
    let mut witnesses = Vec::new();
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
    super::super::witness::check_all(&witnesses, &after, tbl)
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
    let mut witnesses = Vec::new();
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
        let mut witnesses = Vec::new();
        let stats = run(&mut after, tbl, &mut witnesses);
        assert_eq!(stats.comparisons_folded, 1);
        assert_eq!(
            after.blocks[entry].term,
            RTerm::Goto(BlockTarget::bare(def))
        );
        after.verify(tbl).expect("post verify");
        super::super::witness::check_all(&witnesses, &after, tbl)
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
        let mut witnesses = Vec::new();
        let stats = run(&mut func, tbl, &mut witnesses);
        assert_eq!(stats, RangeStats::default());
        assert!(matches!(func.blocks[entry].term, RTerm::Switch { .. }));
    }
}

#[test]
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
                bytes: 4,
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
            OpKind::Const(ConstTree::Scalar { bits: 8, bytes: 4 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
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
                bytes: 4,
            }),
            i32_ty,
            NO_ORIGIN,
        );
        b.terminate(dead, RTerm::Return(Some(err_v)));

        let before = finished(b);
        let mut after = before.clone();
        let mut witnesses = Vec::new();
        let stats = run(&mut after, tbl, &mut witnesses);
        assert_eq!(stats.comparisons_folded, 2);
        assert_eq!(
            after.blocks[entry].term,
            RTerm::Goto(BlockTarget::bare(ok1))
        );
        assert_eq!(after.blocks[ok1].term, RTerm::Goto(BlockTarget::bare(ok2)));
        after.verify(tbl).expect("post verify");
        super::super::witness::check_all(&witnesses, &after, tbl).expect("signed witnesses check");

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
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 1 }),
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
                bytes: 1,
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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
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
        let mut witnesses = Vec::new();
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
    let mut witnesses = Vec::new();
    let stats = run(&mut after, tbl, &mut witnesses);

    // Only `a_lt` in `bb_narrow` folds; `b_lt` and `bb_wide`'s switch MUST stay intact.
    assert_eq!(stats.comparisons_folded, 1);
    assert!(matches!(after.blocks[bb_wide].term, RTerm::Switch { .. }));
    after.verify(tbl).expect("post verify");
    super::super::witness::check_all(&witnesses, &after, tbl).expect("witnesses check");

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
    use crate::jir::types::{AllocatorIdentity, RepresentationCandidate};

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
            kind: mires_object::jir::types::AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: Vec::new(),
            },
            meta: mires_object::jir::types::AdtMeta {
                candidate: RepresentationCandidate::Vec,
                allocator: AllocatorIdentity::Global,
                ..Default::default()
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: true,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: VEC_U8,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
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
    let mut witnesses = Vec::new();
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
    let mut witnesses = Vec::new();
    let stats = run_with_interns_and_facts(&mut func, &tbl, &interns, None, &mut witnesses);
    assert_eq!(
        stats.asserts_removed, 2,
        "expected both 8*h+7 < 128 and wrapping_mul(h,8)+7 < 128 bounds checks eliminated"
    );
    assert_eq!(asserts(&func), 0);
    super::super::witness::check_all(&witnesses, &func, &tbl).expect("witness checks");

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
    let mut ovf_w = Vec::new();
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
    let mut sb_w = Vec::new();
    let sb_stats = run(&mut sb_func, &tbl, &mut sb_w);
    assert_eq!(
        sb_stats.asserts_removed, 1,
        "same-block dominating assert!(h < 16) must prove MulUnchecked(h, 8) < 128"
    );
    super::super::witness::check_all(&sb_w, &sb_func, &tbl).expect("same-block witness checks");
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
    let mut witnesses = Vec::new();
    let stats = run_with_interns_and_facts(&mut func, &tbl, &interns, None, &mut witnesses);
    assert_eq!(
        stats.asserts_removed, 2,
        "both wrapping_add(8*i, 7) < 128 and unchecked_add(8*i, 7) < 128 must fold"
    );
    assert_eq!(asserts(&func), 0);
    super::super::witness::check_all(&witnesses, &func, &tbl)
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
    let mut ovf_w = Vec::new();
    let ovf_stats = run_with_interns_and_facts(&mut ovf_func, &tbl, &interns, None, &mut ovf_w);
    assert_eq!(
        ovf_stats.asserts_removed, 0,
        "potentially wrapping wrapping_add MUST NOT eliminate bounds check"
    );
    assert_eq!(asserts(&ovf_func), 1);
}

#[test]
fn metadata_param_interval_skips_invariant_backedge_and_sibling_field_mut() {
    use crate::jir::types::{AdtKind, AdtMeta, FieldDescriptor, FieldKey};

    const ARR8: TypeId = TypeId(60);
    const REF_ARR8: TypeId = TypeId(61);
    const GUARD_TY: TypeId = TypeId(62);
    const MUT_U32: TypeId = TypeId(63);

    let mut tbl = table();
    let mk_js = |peeled, pf, fields| JsFacts {
        int: None,
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled,
        unsized_tail: None,
        enum_repr: None,
        pointer_form: pf,
        byte_element: false,
        fields,
    };
    tbl.insert(TypeDescriptor {
        id: ARR8,
        name: None,
        kind: TypeKind::Array {
            element: U8,
            length: 8,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::MIN),
        js: mk_js(ARR8, None, Vec::new()),
    });
    tbl.insert(TypeDescriptor {
        id: REF_ARR8,
        name: None,
        kind: TypeKind::Reference {
            pointee: ARR8,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js(REF_ARR8, Some(PointerForm::Thin), Vec::new()),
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
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: guard_fields.clone(),
            },
            meta: AdtMeta::default(),
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js(GUARD_TY, None, guard_fields),
    });
    tbl.insert(TypeDescriptor {
        id: MUT_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js(MUT_U32, Some(PointerForm::Slot), Vec::new()),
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
    let mut w_ok = Vec::new();
    let res_ok = run(&mut f_ok, &tbl, &mut w_ok);
    assert_eq!(
        res_ok.asserts_removed, 1,
        "sibling field mutation and self-looping slice param must still prove i < len == 8"
    );
    assert_eq!(asserts(&f_ok), 0);
    super::super::witness::check_all(&w_ok, &f_ok, &tbl)
        .expect("metadata_param_interval witnesses must verify cleanly");

    // 2. Negative: mutating field 0 (`guard.slice`) invalidates peeling -> assert MUST stay!
    let mut f_bad = build_case(true);
    let mut w_bad = Vec::new();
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
    let mut w = Vec::new();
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
        int: None,
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled: id,
        unsized_tail: None,
        enum_repr: None,
        pointer_form,
        byte_element: false,
        fields: Vec::new(),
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
                    bytes: 1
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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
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
    let mut w1 = Vec::new();
    let s1 = run(&mut mutated, &tbl, &mut w1);
    assert_eq!(
        s1.comparisons_folded, 0,
        "mutated by-value ConstTree::Aggregate must not fold `arr[idx] == 0`"
    );

    // 2. Positive: unmutated by-value `ConstTree::Aggregate` still proves `[126, 126]` and folds.
    let mut unmutated = build_case(false);
    let mut w2 = Vec::new();
    let s2 = run(&mut unmutated, &tbl, &mut w2);
    assert_eq!(
        s2.comparisons_folded, 1,
        "unmutated by-value ConstTree::Aggregate should still prove `[126, 126]`"
    );
    super::super::witness::check_all(&w2, &unmutated, &tbl).expect("witness checks");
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
        int,
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled,
        unsized_tail: None,
        enum_repr: None,
        pointer_form: pf,
        byte_element: false,
        fields: Vec::new(),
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
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            U32,
            NO_ORIGIN,
        );
        b.terminate(exit_bb, RTerm::Return(Some(zero)));
        (finished(b), in_bb, split_bb, ok_bb, nonempty_bb)
    };

    let (mut func_lt, in_bb, split_bb, ok_bb, nonempty_bb) = build_unsigned(BinaryOp::Lt);
    let mut w_lt = Vec::new();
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
    super::super::witness::check_all(&w_lt, &func_lt, &tbl).expect("witness checks");

    // 2. Negative: under `i <= len`, `i <= len` folds, but `rem = len - i` can be `0`, so
    //    `rest_len >= 1` MUST NOT fold (and `ok_le` is inside `rest_len >= 1` so its `Switch`
    //    folds legitimately from the `>= 1` edge!).
    let (mut func_le, in_le, split_le, ok_le, nonempty_le) = build_unsigned(BinaryOp::Le);
    let mut w_le = Vec::new();
    let _s_le =
        run_with_interns_facts_and_effects(&mut func_le, &tbl, &interns, None, None, &mut w_le);
    assert!(matches!(func_le.blocks[in_le].term, RTerm::Goto(ref t) if t.block == split_le));
    assert!(
        matches!(func_le.blocks[split_le].term, RTerm::Switch { .. }),
        "rem >= 1 must NOT fold when only i <= len holds"
    );
    assert!(matches!(func_le.blocks[ok_le].term, RTerm::Goto(ref t) if t.block == nonempty_le));
    super::super::witness::check_all(&w_le, &func_le, &tbl).expect("negative witness checks");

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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            U32,
            NO_ORIGIN,
        );
        b.terminate(exit_bb, RTerm::Return(Some(zero)));
        (finished(b), in_bb, nonempty_bb)
    };
    let (mut sw_lt, sw_in_lt, sw_nonempty_lt) = build_direct_switch(BinaryOp::Lt);
    let mut w_sw_lt = Vec::new();
    let s_sw_lt =
        run_with_interns_facts_and_effects(&mut sw_lt, &tbl, &interns, None, None, &mut w_sw_lt);
    assert_eq!(s_sw_lt.comparisons_folded, 1);
    assert!(matches!(sw_lt.blocks[sw_in_lt].term, RTerm::Goto(ref t) if t.block == sw_nonempty_lt));
    super::super::witness::check_all(&w_sw_lt, &sw_lt, &tbl).expect("direct switch lt witness");

    let (mut sw_le, sw_in_le, _) = build_direct_switch(BinaryOp::Le);
    let mut w_sw_le = Vec::new();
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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(exit_bb, RTerm::Return(Some(f)));
        finished(b)
    };
    let mut s_pos = build_signed(BinaryOp::Lt, BinaryOp::Le);
    let mut ws = Vec::new();
    let stats_pos = run(&mut s_pos, &tbl, &mut ws);
    assert_eq!(stats_pos.comparisons_folded, 1);
    super::super::witness::check_all(&ws, &s_pos, &tbl).expect("signed positive witness");

    let mut s_neg = build_signed(BinaryOp::Le, BinaryOp::Lt);
    let mut wn = Vec::new();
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
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: BOOL,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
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
                bytes: 4,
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
    let mut w_same = Vec::new();
    let stats_same = run(&mut f_same, &tbl, &mut w_same);
    assert_eq!(stats_same.asserts_removed, 1);
    assert_eq!(asserts(&f_same), 0);
    super::super::witness::check_all(&w_same, &f_same, &tbl)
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
    let mut w_reread = Vec::new();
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
    let mk_js = |peeled: TypeId| JsFacts {
        int: None,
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
            bytes: 1,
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
    let mut ws = Vec::new();
    let stats = run(&mut func, &tbl, &mut ws);
    assert_eq!(
        stats.asserts_removed, 1,
        "259-element inline LUT must be bounded by the 512 cap"
    );
    super::super::witness::check_all(&ws, &func, &tbl).expect("LUT bounds witness verifies");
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
    let mut w_ok = Vec::new();
    let stats_ok = run(&mut f_ok, &tbl, &mut w_ok);
    assert_eq!(stats_ok.asserts_removed, 1);
    assert!(
        w_ok.iter().any(|w| matches!(
            w,
            Witness::BoundsRemoved {
                fact: BoundsFact::Chain(steps),
                ..
            } if steps.iter().any(|s| matches!(s, ChainStep::AddSubMonotone { offset: 2, .. }))
        )),
        "expected AddSubMonotone chain witness, got {w_ok:?}"
    );
    super::super::witness::check_all(&w_ok, &f_ok, &tbl)
        .expect("AddSubMonotone witness must verify");

    // Corrupted witness (wrong offset) must be rejected.
    let mut w_bad = w_ok.clone();
    if let Witness::BoundsRemoved {
        fact: BoundsFact::Chain(steps),
        ..
    } = &mut w_bad[0]
    {
        if let ChainStep::AddSubMonotone { offset, .. } = &mut steps[0] {
            *offset = 3;
        }
    }
    assert!(super::super::witness::check_all(&w_bad, &f_ok, &tbl).is_err());

    // Negative: without `pos < len` bounding `pos <= u32::MAX - 2`, `pos + 2` could wrap!
    let mut f_wrap = build(false);
    let mut w_wrap = Vec::new();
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
    let mk_js = |peeled: TypeId| JsFacts {
        int: None,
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
        let mut ws = Vec::new();
        let stats = run(&mut func, &tbl, &mut ws);
        assert_eq!(stats.asserts_removed, 1);
        super::super::witness::check_all(&ws, &func, &tbl).expect("16..64 witness verifies");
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
        int: Some(IntFacts {
            signed: true,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled: I32,
        unsized_tail: None,
        enum_repr: None,
        pointer_form: None,
        byte_element: false,
        fields: Vec::new(),
    };
    tbl.insert(TypeDescriptor {
        id: I32,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: sized,
        js: i32_js.clone(),
    });
    i32_js.int = None;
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
        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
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
    use crate::jir::types::{AllocatorIdentity, RepresentationCandidate};

    let mut tbl = table();
    const VEC_U8: TypeId = TypeId(150);
    const MUT_REF_VEC_U8: TypeId = TypeId(151);
    const REF_VEC_U8: TypeId = TypeId(152);
    let sized = LayoutFacts::unknown(true);
    let mk_js = |peeled: TypeId, is_indirect: bool| JsFacts {
        int: None,
        is_indirect,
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
    tbl.insert(TypeDescriptor {
        id: VEC_U8,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 150,
            },
            args: vec![U8],
            kind: mires_object::jir::types::AdtKind::Struct {
                name: StrId(0),
                fields: Vec::new(),
            },
            meta: mires_object::jir::types::AdtMeta {
                candidate: RepresentationCandidate::Vec,
                allocator: AllocatorIdentity::Global,
                ..Default::default()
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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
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
        let mut ws = Vec::new();
        let stats = run(&mut func, &tbl, &mut ws);
        assert_eq!(
            stats.asserts_removed, 1,
            "SSA VecFromElem with whole-Vec Drop must unify length with m"
        );
        super::super::witness::check_all(&ws, &func, &tbl)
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
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: BOOL,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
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
    let mut ws = Vec::new();
    let stats = run(&mut func, &tbl, &mut ws);
    assert_eq!(
        stats.asserts_removed, 1,
        "single-predecessor min(a, len) diamond must prove i < m <= len"
    );
    assert!(
        ws.iter().any(|w| matches!(
            w,
            Witness::BoundsRemoved {
                fact: BoundsFact::Chain(steps),
                ..
            } if steps.iter().any(|s| matches!(s, ChainStep::MinParam { .. }))
        )),
        "expected MinParam chain witness, got {ws:?}"
    );
    super::super::witness::check_all(&ws, &func, &tbl)
        .expect("single-predecessor MinParam witness must verify");
}

#[test]
fn native_map_with_capacity_range_check_elision_and_witness() {
    use crate::jir::repr::{NativeMapKind, NativeMapMeta, NativeMapOp};

    let tbl = table();
    let mk_meta = |kind: NativeMapKind| NativeMapMeta {
        map_ty: U32,
        key_ty: U32,
        val_ty: Some(U32),
        kind,
        unboxed_values: true,
        preserve_key: false,
        tier1_key_code: 0,
        tier1_val_code: 4,
        tier1_key_is_bool: false,
        is_btree_str: false,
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
    let mut w_js = Vec::new();
    let stats_js = run(&mut f_js, &tbl, &mut w_js);
    assert_eq!(stats_js.comparisons_folded, 1);
    match &f_js.blocks[work_js].plain_ops[0].kind {
        OpKind::NativeMap(m) => {
            assert!(!m.meta.checks_hash_capacity);
            assert_eq!(m.action, NativeMapAction::New);
        }
        other => panic!("expected NativeMap, got {other:?}"),
    }
    super::super::witness::check_all(&w_js, &f_js, &tbl)
        .expect("JsMap HashCapacityCheckElided witness must verify");

    // Positive 2: Tier1Map clears `checks_hash_capacity` while preserving `WithCapacity { cap }`.
    let (mut f_t1, work_t1, cap_t1) = build(NativeMapKind::Tier1Map, true);
    let mut w_t1 = Vec::new();
    let stats_t1 = run(&mut f_t1, &tbl, &mut w_t1);
    assert_eq!(stats_t1.comparisons_folded, 1);
    match &f_t1.blocks[work_t1].plain_ops[0].kind {
        OpKind::NativeMap(m) => {
            assert!(!m.meta.checks_hash_capacity);
            assert_eq!(m.action, NativeMapAction::WithCapacity { cap: cap_t1 });
        }
        other => panic!("expected NativeMap, got {other:?}"),
    }
    super::super::witness::check_all(&w_t1, &f_t1, &tbl)
        .expect("Tier1Map HashCapacityCheckElided witness must verify");

    // Negative 1: unconstrained `u32` capacity must keep `checks_hash_capacity == true`.
    let (mut f_unb, work_unb, cap_unb) = build(NativeMapKind::JsMap, false);
    let mut w_unb = Vec::new();
    let stats_unb = run(&mut f_unb, &tbl, &mut w_unb);
    assert_eq!(stats_unb.comparisons_folded, 0);
    match &f_unb.blocks[work_unb].plain_ops[0].kind {
        OpKind::NativeMap(m) => assert!(m.meta.checks_hash_capacity),
        other => panic!("expected NativeMap, got {other:?}"),
    }

    // Negative 2: corrupted witness (`cap_hi > 0x2fff_ffff` or unconstrained entry param) fails.
    assert!(super::super::witness::check_all(
        &[Witness::HashCapacityCheckElided {
            block: work_unb,
            cap: cap_unb,
            cap_hi: 1024,
        }],
        &f_unb,
        &tbl,
    )
    .is_err());
    assert!(super::super::witness::check_all(
        &[Witness::HashCapacityCheckElided {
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
        OpKind::Const(ConstTree::Scalar { bits: 31, bytes: 4 }),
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
            bytes: 4,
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
    let mut witnesses = Vec::new();
    let stats = run(&mut func, &tbl, &mut witnesses);
    assert_eq!(
        stats.asserts_removed, 3,
        "all 3 non-negative bitmask bounds checks must elide while negative mask stays: {stats:?}"
    );
    assert_eq!(asserts(&func), 1);
    super::super::witness::check_all(&witnesses, &func, &tbl)
        .expect("bitmask bounds witnesses must verify");
}

#[test]
fn integer_min_sum_cancel_and_sub_base_elide_with_witness() {
    let mut tbl = table();
    const BOOL: TypeId = TypeId(160);
    const TUP_U32_BOOL: TypeId = TypeId(161);
    let sized = LayoutFacts::unknown(true);
    let mk_js = |peeled: TypeId| JsFacts {
        int: None,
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
        let mut witnesses = Vec::new();
        let stats = run_with_interns_and_facts(&mut func, &tbl, &interns, None, &mut witnesses);
        assert_eq!(
            stats.asserts_removed, 3,
            "all 3 integer_min SumCancel bounds checks (Same, SubMonotone, LeGuard) must elide: {stats:?}"
        );
        assert_eq!(asserts(&func), 0);
        super::super::witness::check_all_with_interns(
            &witnesses,
            &func,
            &tbl,
            Some(&interns),
            None,
        )
        .expect("all integer_min SumCancel witnesses must verify");

        // Corrupted witness: dropping `interns` must fail closed on `MinIntrinsic`!
        assert!(
            super::super::witness::check_all(&witnesses, &func, &tbl).is_err(),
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
        let mut witnesses = Vec::new();
        let stats = run(&mut func, &tbl, &mut witnesses);
        assert_eq!(
            stats.asserts_removed, 1,
            "one-sided if-clamp min(258, r - i) must elide buf[i + h]: {stats:?}"
        );
        assert_eq!(asserts(&func), 0);
        super::super::witness::check_all(&witnesses, &func, &tbl)
            .expect("one-sided if-clamp witness must verify");
    }
}

#[test]
fn mutated_const_aggregate_struct_field_does_not_prove_smi_i31() {
    use crate::jir::types::{AdtKind, AdtMeta, FieldDescriptor, FieldKey, IntWidth};
    use mires_object::jir::semantic::ConstTree;

    const U16: TypeId = TypeId(70);
    const ADLER_TY: TypeId = TypeId(71);
    const MUT_ADLER: TypeId = TypeId(72);

    let mut interns = Interns::new();
    let f_a = interns.strings.intern("a".to_owned());
    let f_b = interns.strings.intern("b".to_owned());
    let mut tbl = table();
    let plain_js = |id: TypeId, int: Option<IntFacts>, pointer_form: Option<PointerForm>| JsFacts {
        int,
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled: id,
        unsized_tail: None,
        enum_repr: None,
        pointer_form,
        byte_element: false,
        fields: Vec::new(),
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
            meta: AdtMeta::default(),
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: adler_fields.clone(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(2).unwrap()),
        js: JsFacts {
            is_indirect: true,
            fields: adler_fields,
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
                ConstTree::Scalar { bits: 1, bytes: 2 },
                ConstTree::Scalar { bits: 0, bytes: 2 },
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
