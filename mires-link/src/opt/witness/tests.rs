use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::item::JsName;
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{
    BlockTarget, Func, FuncBuilder, InvokeOp, OpKind, Proj, RAssertMessage, RBlockId, RCallee,
    RTerm, Root, SwitchCase, ThrowingOpKind,
};
use crate::jir::semantic::{
    AbiSignature, BinaryOp, CallSemantic, ConstTree, DefinitionId, DropGlue, HostPayload, ItemId,
    Signature, StandardOperation, TypeId, UnaryOp,
};
use crate::jir::types::{
    IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, TypeDescriptor, TypeKind,
};
use crate::jir::{OriginId, TypeTable};

const I32: TypeId = TypeId(1);

fn mk_js_facts(peeled: TypeId, int: Option<IntFacts>) -> JsFacts {
    JsFacts {
        shape: int.map_or(JsShape::Plain, JsShape::Int),
        ..JsFacts::plain(peeled)
    }
}

fn mk_int_desc(id: TypeId, signed: bool, bits: u32) -> TypeDescriptor {
    let width = mires_object::jir::types::IntWidth::from_bits(bits).unwrap();
    TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Integer { signed, width },
        layout: LayoutFacts::sized(
            u64::from(width.bytes()),
            std::num::NonZeroU64::new(u64::from(width.bytes())).unwrap(),
        ),
        js: mk_js_facts(id, Some(IntFacts { signed, width })),
    }
}

fn mk_bool_desc(id: TypeId) -> TypeDescriptor {
    TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: mk_js_facts(id, None),
    }
}

fn table() -> TypeTable {
    let mut table = TypeTable::new();
    table.insert(mk_int_desc(I32, true, 32));
    table
}

fn empty() -> Func {
    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 0,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature::default(),
            arguments: Vec::new(),
            result: I32,
        },
    );
    let zero = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        I32,
        OriginId(0),
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(zero)));
    b.finish()
}

#[test]
fn const_fold_reevaluates_signed_comparisons() {
    let table = table();
    let fold = |result| ClosedWitness::ConstFold {
        op: CmpOp::Lt,
        ty: I32,
        l: ScalarBits {
            bits: u32::MAX as u128,
            bytes: IntBytes::B4,
        },
        r: ScalarBits {
            bits: 4,
            bytes: IntBytes::B4,
        },
        result,
    };
    assert!(fold(true).check(&table).is_ok());
    assert!(fold(false).check(&table).is_err());
    assert!(Witness::from(fold(true)).is_renumber_safe());
    assert!(!Witness::from(fold(true)).is_anchored());
}

#[test]
fn const_arith_fold_reevaluates_wrapping_and_guards_div_overflow() {
    let mut tbl = table();
    let u8_ty = TypeId(10);
    let i8_ty = TypeId(11);
    let i128_ty = TypeId(12);
    tbl.insert(mk_int_desc(u8_ty, false, 8));
    tbl.insert(mk_int_desc(i8_ty, true, 8));
    tbl.insert(mk_int_desc(i128_ty, true, 128));

    assert!(ClosedWitness::ConstArithFold {
        op: ConstArithOp::Add,
        ty: u8_ty,
        l: ScalarBits {
            bits: 250,
            bytes: IntBytes::B1,
        },
        r: ScalarBits {
            bits: 10,
            bytes: IntBytes::B1,
        },
        result: ScalarBits {
            bits: 4,
            bytes: IntBytes::B1,
        },
    }
    .check(&tbl)
    .is_ok());
    assert!(ClosedWitness::ConstArithFold {
        op: ConstArithOp::Add,
        ty: u8_ty,
        l: ScalarBits {
            bits: 250,
            bytes: IntBytes::B1,
        },
        r: ScalarBits {
            bits: 10,
            bytes: IntBytes::B1,
        },
        result: ScalarBits {
            bits: 260,
            bytes: IntBytes::B1,
        },
    }
    .check(&tbl)
    .is_err());

    assert!(ClosedWitness::ConstArithFold {
        op: ConstArithOp::Shr,
        ty: i8_ty,
        l: ScalarBits {
            bits: 0x80,
            bytes: IntBytes::B1,
        },
        r: ScalarBits {
            bits: 1,
            bytes: IntBytes::B4,
        },
        result: ScalarBits {
            bits: 0xc0,
            bytes: IntBytes::B1,
        },
    }
    .check(&tbl)
    .is_ok());

    for bad in [
        ClosedWitness::ConstArithFold {
            op: ConstArithOp::Div,
            ty: i128_ty,
            l: ScalarBits {
                bits: i128::MIN as u128,
                bytes: IntBytes::B16,
            },
            r: ScalarBits {
                bits: (-1i128) as u128,
                bytes: IntBytes::B16,
            },
            result: ScalarBits {
                bits: 0,
                bytes: IntBytes::B16,
            },
        },
        ClosedWitness::ConstArithFold {
            op: ConstArithOp::Rem,
            ty: i8_ty,
            l: ScalarBits {
                bits: 0x80,
                bytes: IntBytes::B1,
            },
            r: ScalarBits {
                bits: 0xff,
                bytes: IntBytes::B1,
            },
            result: ScalarBits {
                bits: 0,
                bytes: IntBytes::B1,
            },
        },
        ClosedWitness::ConstArithFold {
            op: ConstArithOp::Div,
            ty: u8_ty,
            l: ScalarBits {
                bits: 7,
                bytes: IntBytes::B1,
            },
            r: ScalarBits {
                bits: 0,
                bytes: IntBytes::B1,
            },
            result: ScalarBits {
                bits: 0,
                bytes: IntBytes::B1,
            },
        },
    ] {
        assert!(bad.check(&tbl).is_err());
    }
}

#[test]
fn branch_fold_reselects_the_case() {
    let table = table();
    let fold = |taken| ClosedWitness::BranchFold {
        scrut: 0x1_0000_0001,
        bytes: IntBytes::B4,
        cases: vec![(1, RBlockId(7)), (2, RBlockId(8))],
        default: RBlockId(9),
        taken: RBlockId(taken),
    };
    assert!(fold(7).check(&table).is_ok());
    assert!(fold(9).check(&table).is_err());
}

#[test]
fn parse_env_flag_distinguishes_truthy_and_falsy_values() {
    assert!(crate::env::is_truthy_or_selector("1"));
    assert!(crate::env::is_truthy_or_selector("true"));
    assert!(crate::env::is_truthy_or_selector("ON"));
    assert!(crate::env::is_truthy_or_selector("yes"));
    assert!(!crate::env::is_truthy_or_selector(""));
    assert!(!crate::env::is_truthy_or_selector("0"));
    assert!(!crate::env::is_truthy_or_selector("false"));
    assert!(!crate::env::is_truthy_or_selector("OFF"));
    assert!(!crate::env::is_truthy_or_selector("no"));
}

#[test]
fn strict_zero_failures_guard_restores_previous_state() {
    let before = WitnessStrictness::load();
    {
        let _noop = StrictZeroFailuresGuard::scoped_strictness(WitnessStrictness::Inherit);
        assert_eq!(WitnessStrictness::load(), before);
        let _on = StrictZeroFailuresGuard::scoped(Some(true));
        assert_eq!(WitnessStrictness::load(), WitnessStrictness::Strict);
        {
            let _off = StrictZeroFailuresGuard::scoped_strictness(WitnessStrictness::Relaxed);
            assert_eq!(WitnessStrictness::load(), WitnessStrictness::Relaxed);
        }
        assert_eq!(WitnessStrictness::load(), WitnessStrictness::Strict);
    }
    assert_eq!(WitnessStrictness::load(), before);
}

#[test]
fn numeric_bounds_witness_cross_checks_ordering_and_concrete_consts() {
    const U32: TypeId = TypeId(102);
    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(U32, false, 32));

    let item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 57,
        },
        instantiation: 0,
    };
    let mut b = FuncBuilder::new(
        item,
        Signature {
            abi: AbiSignature::default(),
            arguments: vec![U32],
            result: U32,
        },
    );
    let entry = FuncBuilder::ENTRY;
    let p_idx = b.param(U32, OriginId(0));
    let c3 = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 3,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let c4 = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 4,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let c4_copy = b.op(entry, OpKind::Copy(c4), U32, OriginId(0));
    let c8 = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 8,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let c10 = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 10,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let c10_copy = b.op(entry, OpKind::Copy(c10), U32, OriginId(0));
    b.terminate(entry, RTerm::Return(Some(p_idx)));
    let func = b.finish();

    let mk = |index, length, index_hi, length_lo| {
        [AnchoredWitness::BoundsRemoved {
            block: entry,
            index,
            length,
            fact: BoundsFact::Numeric(
                NumericBound::try_new(index_hi, length_lo).expect("valid numeric bound"),
            ),
        }]
    };

    assert!(NumericBound::try_new(8, 8).is_none());
    assert!(NumericBound::try_new(9, 8).is_none());
    assert!(check_anchored(&mk(c3, c8, 3, 8), &func, &tbl).is_ok());
    assert!(check_anchored(&mk(c3, c8, 5, 6), &func, &tbl).is_ok());
    assert!(check_anchored(&mk(c10, c8, 3, 8), &func, &tbl).is_err());
    assert!(check_anchored(&mk(c10_copy, c8, 3, 8), &func, &tbl).is_err());
    assert!(check_anchored(&mk(c3, c4, 3, 8), &func, &tbl).is_err());
    assert!(check_anchored(&mk(c3, c4_copy, 3, 8), &func, &tbl).is_err());
}

#[test]
fn dominating_guard_checks_dominance_establishment_and_polarity() {
    const U32: TypeId = TypeId(101);
    const BOOL: TypeId = TypeId(102);
    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(U32, false, 32));
    tbl.insert(mk_bool_desc(BOOL));

    let item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 56,
        },
        instantiation: 0,
    };
    let mut b = FuncBuilder::new(
        item,
        Signature {
            abi: AbiSignature::default(),
            arguments: vec![U32, U32, U32],
            result: U32,
        },
    );
    let entry = FuncBuilder::ENTRY;
    let i = b.param(U32, OriginId(0));
    let j = b.param(U32, OriginId(0));
    let len = b.param(U32, OriginId(0));
    let guarded = b.block();
    let other = b.block();
    let target = b.block();
    let merged = b.block();

    let cond_a = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: i,
            r: len,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );
    let cond_b = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: j,
            r: len,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: cond_a,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, other)],
            default: BlockTarget::bare(guarded),
        },
    );
    b.terminate(guarded, RTerm::Goto(BlockTarget::bare(target)));
    b.terminate(target, RTerm::Return(Some(i)));
    b.effect(
        other,
        OpKind::Assert {
            cond: cond_b,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: len,
                index: j,
            },
            track_caller: CallerLocation::None,
        },
        OriginId(0),
    );
    b.terminate(
        other,
        RTerm::Switch {
            scrut: cond_b,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, merged)],
            default: BlockTarget::bare(merged),
        },
    );
    b.terminate(merged, RTerm::Return(Some(j)));
    let func = b.finish();

    let witness_at = |site_block, idx, guard_block, cond, offset_index, offset_fact, strict| {
        [AnchoredWitness::BoundsRemoved {
            block: site_block,
            index: idx,
            length: len,
            fact: BoundsFact::Dominating {
                guard: GuardSite {
                    block: guard_block,
                    cond,
                },
                offset_index,
                offset_fact,
                strict,
            },
        }]
    };

    assert!(check_anchored(
        &witness_at(target, i, guarded, cond_a, 0, 0, true),
        &func,
        &tbl
    )
    .is_ok());
    assert!(check_anchored(
        &witness_at(merged, j, other, cond_b, 0, 0, true),
        &func,
        &tbl
    )
    .is_ok());
    assert!(check_anchored(
        &witness_at(other, i, other, cond_a, 0, 0, true),
        &func,
        &tbl
    )
    .is_err());
    assert!(check_anchored(
        &witness_at(target, i, guarded, cond_b, 0, 0, true),
        &func,
        &tbl
    )
    .is_err());
    assert!(check_anchored(
        &witness_at(other, i, entry, cond_a, 0, 0, true),
        &func,
        &tbl
    )
    .is_err());
    assert!(check_anchored(
        &witness_at(merged, j, merged, cond_b, 0, 0, true),
        &func,
        &tbl
    )
    .is_err());
    assert!(check_anchored(
        &witness_at(target, i, guarded, cond_a, 2, 1, true),
        &func,
        &tbl
    )
    .is_err());
}

#[test]
fn dominating_guard_verifies_operands_direction_and_affine_offsets() {
    const U32: TypeId = TypeId(101);
    const BOOL: TypeId = TypeId(102);
    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(U32, false, 32));
    tbl.insert(mk_bool_desc(BOOL));

    let item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 58,
        },
        instantiation: 0,
    };
    let mut b = FuncBuilder::new(
        item,
        Signature {
            abi: AbiSignature::default(),
            arguments: vec![U32, U32, U32, U32],
            result: U32,
        },
    );
    let entry = FuncBuilder::ENTRY;
    let i = b.param(U32, OriginId(0));
    let j = b.param(U32, OriginId(0));
    let len = b.param(U32, OriginId(0));
    let other_len = b.param(U32, OriginId(0));
    let body = b.block();

    let one = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let two = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 2,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let i_plus_1 = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: i,
            r: one,
            ty: U32,
        },
        U32,
        OriginId(0),
    );
    let i_plus_2 = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: i,
            r: two,
            ty: U32,
        },
        U32,
        OriginId(0),
    );

    let c_len_gt_i = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Gt,
            l: len,
            r: i,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );
    let c_len_lt_i = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: len,
            r: i,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );
    let c_i_gt_len = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Gt,
            l: i,
            r: len,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );
    let c_j_lt_len = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: j,
            r: len,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );
    let c_i_lt_other = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: i,
            r: other_len,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );
    let c_i_plus_2_le_len = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Le,
            l: i_plus_2,
            r: len,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );

    for cond in [
        c_len_gt_i,
        c_len_lt_i,
        c_i_gt_len,
        c_j_lt_len,
        c_i_lt_other,
        c_i_plus_2_le_len,
    ] {
        b.effect(
            entry,
            OpKind::Assert {
                cond,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: len,
                    index: i,
                },
                track_caller: CallerLocation::None,
            },
            OriginId(0),
        );
    }
    b.terminate(entry, RTerm::Goto(BlockTarget::bare(body)));
    b.terminate(body, RTerm::Return(Some(i_plus_1)));
    let func = b.finish();

    let mk = |index, cond, offset_index, offset_fact, strict| {
        [AnchoredWitness::BoundsRemoved {
            block: body,
            index,
            length: len,
            fact: BoundsFact::Dominating {
                guard: GuardSite { block: entry, cond },
                offset_index,
                offset_fact,
                strict,
            },
        }]
    };

    // Valid: `len > i` proves `i < len`, and `i + 2 <= len` proves `i + 1 < len`.
    assert!(check_anchored(&mk(i, c_len_gt_i, 0, 0, true), &func, &tbl).is_ok());
    assert!(check_anchored(&mk(i_plus_1, c_i_plus_2_le_len, 1, 2, false), &func, &tbl).is_ok());
    assert!(check_anchored(&mk(i, c_i_plus_2_le_len, 0, 2, false), &func, &tbl).is_ok());

    // Invalid: reversed (`len < i`), wrong direction (`i > len`), wrong index (`j < len`),
    // wrong length (`i < other_len`), and insufficient offset (`len > i` for `i + 1 < len`).
    assert!(check_anchored(&mk(i, c_len_lt_i, 0, 0, true), &func, &tbl).is_err());
    assert!(check_anchored(&mk(i, c_i_gt_len, 0, 0, true), &func, &tbl).is_err());
    assert!(check_anchored(&mk(i, c_j_lt_len, 0, 0, true), &func, &tbl).is_err());
    assert!(check_anchored(&mk(i, c_i_lt_other, 0, 0, true), &func, &tbl).is_err());
    assert!(check_anchored(&mk(i_plus_1, c_len_gt_i, 0, 0, true), &func, &tbl).is_err());
}

#[test]
fn bitmask_monotone_arena_and_local_bounded_vec_witnesses_fail_closed() {
    use crate::analysis::arena::{ArenaFieldKind, ArenaInvariant, ProgramBoundsFacts};

    const U32: TypeId = TypeId(100);
    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(U32, false, 32));

    let item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 55,
        },
        instantiation: 0,
    };
    let mut b = FuncBuilder::new(
        item,
        Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![U32, U32],
            result: U32,
        },
    );
    let x = b.param(U32, OriginId(0));
    let len = b.param(U32, OriginId(0));
    let one = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let mask = b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Sub,
            l: len,
            r: one,
            ty: U32,
        },
        U32,
        OriginId(0),
    );
    let masked = b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l: x,
            r: mask,
            ty: U32,
        },
        U32,
        OriginId(0),
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(masked)));
    let func = b.finish();

    let bad_bitmask = [AnchoredWitness::BoundsRemoved {
        block: FuncBuilder::ENTRY,
        index: masked,
        length: len,
        fact: BoundsFact::Bitmask {
            and_val: masked,
            mask_val: mask,
            len_val: len,
            nonzero_guard: None,
        },
    }];
    assert!(check_anchored_with_context(&bad_bitmask, &func, &tbl, None).is_err());

    let node_def = DefinitionId {
        crate_id: 7,
        local_hash: 99,
    };
    let arena_w = [AnchoredWitness::BoundsRemoved {
        block: FuncBuilder::ENTRY,
        index: x,
        length: len,
        fact: BoundsFact::MonotoneArena {
            elem_def: node_def,
            sentinel: None,
            source: ArenaIndexSource::Field(0),
        },
    }];
    assert!(check_anchored_with_context(&arena_w, &func, &tbl, None).is_err());

    let mut facts = ProgramBoundsFacts::default();
    let mut fields = BTreeMap::new();
    fields.insert(
        0,
        ArenaFieldKind::ValidOrSentinel {
            sentinel: u32::MAX as u128,
        },
    );
    facts.arenas.insert(
        node_def,
        ArenaInvariant {
            elem_def: node_def,
            fields,
            holder_fields: BTreeSet::new(),
        },
    );
    assert!(check_anchored_with_context(&arena_w, &func, &tbl, Some(&facts)).is_err());

    let arena_bogus_guard = [AnchoredWitness::BoundsRemoved {
        block: FuncBuilder::ENTRY,
        index: x,
        length: len,
        fact: BoundsFact::MonotoneArena {
            elem_def: node_def,
            sentinel: Some(SentinelGuard {
                value: u32::MAX as u128,
                guard: GuardSite {
                    block: FuncBuilder::ENTRY,
                    cond: x,
                },
            }),
            source: ArenaIndexSource::Field(0),
        },
    }];
    assert!(check_anchored_with_context(&arena_bogus_guard, &func, &tbl, Some(&facts)).is_err());

    let bad_local_vec = [AnchoredWitness::BoundsRemoved {
        block: FuncBuilder::ENTRY,
        index: x,
        length: len,
        fact: BoundsFact::LocalBoundedVec {
            vec_root: LocalVecRoot::Value(x),
            load_val: x,
            sub_offset: SubOffset::Guarded {
                offset: NonZeroU128::new(1).unwrap(),
                guard: GuardSite {
                    block: FuncBuilder::ENTRY,
                    cond: x,
                },
            },
        },
    }];
    assert!(check_anchored_with_context(&bad_local_vec, &func, &tbl, None).is_err());
}

#[test]
fn slice_cursor_loop_witness_accepts_valid_and_rejects_bad_init_or_step() {
    const U32: TypeId = TypeId(230);
    const BOOL: TypeId = TypeId(231);
    const SLICE_U32: TypeId = TypeId(232);
    const REF_SLICE_U32: TypeId = TypeId(233);
    const REF_U32: TypeId = TypeId(234);

    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(U32, false, 32));
    tbl.insert(mk_bool_desc(BOOL));
    tbl.insert(TypeDescriptor {
        id: SLICE_U32,
        name: None,
        kind: TypeKind::Slice(U32),
        layout: LayoutFacts::default(),
        js: mk_js_facts(SLICE_U32, None),
    });
    tbl.insert(TypeDescriptor {
        id: REF_SLICE_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: SLICE_U32,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js_facts(REF_SLICE_U32, None),
    });
    tbl.insert(TypeDescriptor {
        id: REF_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js_facts(REF_U32, None),
    });

    let build = |init_val: u128, step_val: u128| {
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 230,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(
            item,
            Signature {
                abi: AbiSignature::default(),
                arguments: vec![REF_SLICE_U32],
                result: U32,
            },
        );
        let preheader = FuncBuilder::ENTRY;
        let header = b.block();
        let direct = b.block();
        let body = b.block();
        let exit = b.block();
        let src = b.param(REF_SLICE_U32, OriginId(0));
        let len = b.op(
            preheader,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: src,
                ty: U32,
            },
            U32,
            OriginId(0),
        );
        let init = b.op(
            preheader,
            OpKind::Const(ConstTree::Scalar {
                bits: init_val,
                width: IntWidth::W32,
            }),
            U32,
            OriginId(0),
        );
        b.terminate(preheader, RTerm::Goto(BlockTarget::new(header, vec![init])));

        let cursor = b.block_param(header, U32, OriginId(0));
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: cursor,
                r: len,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::new(direct, vec![cursor]),
            },
        );

        let body_cursor = b.block_param(direct, U32, OriginId(0));
        let _item_ref = b.op(
            direct,
            OpKind::BorrowView {
                root: Root::Value(src),
                path: vec![Proj::Deref, Proj::Index(body_cursor)],
                mutable: false,
            },
            REF_U32,
            OriginId(0),
        );
        let step = b.op(
            direct,
            OpKind::Const(ConstTree::Scalar {
                bits: step_val,
                width: IntWidth::W32,
            }),
            U32,
            OriginId(0),
        );
        let next = b.op(
            direct,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: body_cursor,
                r: step,
                ty: U32,
            },
            U32,
            OriginId(0),
        );
        b.terminate(direct, RTerm::Goto(BlockTarget::bare(body)));
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
        b.terminate(exit, RTerm::Return(Some(len)));
        let func = b.finish();
        let w = AnchoredWitness::SliceCursorLoop {
            preheader,
            header,
            direct,
            body,
            exit,
            source: src,
            len,
            bound_len: len,
            cursor,
            body_cursor,
            next,
        };
        (func, w)
    };

    let (ok_func, ok_w) = build(0, 1);
    assert!(Witness::from(ok_w.clone()).is_anchored());
    assert!(!Witness::from(ok_w.clone()).is_renumber_safe());
    assert!(ok_w.check(&ok_func, &tbl).is_ok());
    assert!(ok_w.check_with_context(&ok_func, &tbl, None).is_ok());
    assert!(check_anchored(std::slice::from_ref(&ok_w), &ok_func, &tbl).is_ok());

    let mut batch = WitnessBatch::new();
    assert!(!batch.has_anchored());
    batch.record_anchored(ok_w);
    assert!(batch.has_anchored());
    assert!(batch.check(&ok_func, &tbl).is_ok());
    batch.corrupt(WitnessFaultTarget {
        general: false,
        slice_iter: true,
        prune_invoke: false,
    });
    assert!(batch.check(&ok_func, &tbl).is_err());

    let (bad_init_func, bad_init_w) = build(1, 1);
    assert!(check_anchored(&[bad_init_w], &bad_init_func, &tbl).is_err());

    let (bad_step_func, bad_step_w) = build(0, 2);
    assert!(check_anchored(&[bad_step_w], &bad_step_func, &tbl).is_err());
}

#[test]
fn invoke_pruning_witness_accepts_branching_dag_and_rejects_unsound_dags() {
    let mut interns = Interns::new();
    let bool_ty = TypeId(2);
    let raw_i32_ty = TypeId(3);
    interns.intern_type(mk_int_desc(I32, true, 32));
    interns.intern_type(mk_bool_desc(bool_ty));
    interns.intern_type(TypeDescriptor {
        id: raw_i32_ty,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: I32,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
        js: mk_js_facts(raw_i32_ty, None),
    });

    let sig = Signature {
        abi: AbiSignature::default(),
        arguments: Vec::new(),
        result: I32,
    };
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: 7,
        },
        instantiation: 0,
    };
    let host = HostPayload::Marker {
        section: interns.intern_str("mires.host.invoke"),
        def: item.definition,
        helpers: Vec::new(),
    };

    let mut b = FuncBuilder::new(item, sig.clone());
    let flag_cell = b.cell(bool_ty, false, OriginId(0));
    let zero = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        I32,
        OriginId(0),
    );
    let t_bool = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W8,
        }),
        bool_ty,
        OriginId(0),
    );
    b.effect(
        FuncBuilder::ENTRY,
        OpKind::CellAlloc(flag_cell),
        OriginId(0),
    );
    let normal = b.block();
    let u_head = b.block();
    let u_a = b.block();
    let u_b = b.block();
    let u_tail = b.block();
    b.invoke_effect(
        FuncBuilder::ENTRY,
        ThrowingOpKind::Host {
            payload: host.clone(),
            args: Vec::new(),
        },
        OriginId(0),
        BlockTarget::bare(normal),
        BlockTarget::bare(u_head),
    );
    b.terminate(normal, RTerm::Return(Some(zero)));
    let loaded = b.op(u_head, OpKind::CellLoad(flag_cell), bool_ty, OriginId(0));
    b.effect(
        u_head,
        OpKind::CellStore {
            cell: flag_cell,
            v: t_bool,
        },
        OriginId(0),
    );
    let eq = b.op(
        u_head,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: loaded,
            r: t_bool,
            ty: bool_ty,
        },
        bool_ty,
        OriginId(0),
    );
    b.terminate(
        u_head,
        RTerm::Switch {
            scrut: eq,
            scrut_ty: bool_ty,
            cases: vec![SwitchCase::bare(1, u_a)],
            default: BlockTarget::bare(u_b),
        },
    );
    b.effect(
        u_a,
        OpKind::Drop {
            root: Root::Value(zero),
            path: Vec::new(),
            glue: DropGlue::None,
        },
        OriginId(0),
    );
    b.terminate(u_a, RTerm::Goto(BlockTarget::bare(u_tail)));
    b.terminate(u_b, RTerm::Goto(BlockTarget::bare(u_tail)));
    b.terminate(u_tail, RTerm::Throw(None));
    let valid_func = b.finish();

    let site = [InvokePrunedSite {
        block: FuncBuilder::ENTRY,
        reason: InvokePruneReason::NoopUnwindChain,
    }];
    let empty_table = BTreeMap::new();
    let empty_funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    let empty_live = BTreeSet::new();
    check_invoke_pruning(
        &valid_func,
        &interns,
        &site,
        &empty_table,
        &empty_funcs,
        &empty_live,
        &[],
    )
    .expect("witness must accept sound branching cleanup DAG");

    let mut cyc = valid_func;
    cyc.blocks[u_a].term = RTerm::Goto(BlockTarget::bare(u_head));
    let err = check_invoke_pruning(
        &cyc,
        &interns,
        &site,
        &empty_table,
        &empty_funcs,
        &empty_live,
        &[],
    )
    .expect_err("witness must reject cycle in cleanup DAG");
    assert!(err.to_string().contains("cycle"), "unexpected error: {err}");

    let mut esc = FuncBuilder::new(item, sig);
    let esc_cell = esc.cell(I32, true, OriginId(0));
    let val = esc.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 7,
            width: IntWidth::W32,
        }),
        I32,
        OriginId(0),
    );
    esc.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(esc_cell), OriginId(0));
    let _raw = esc.op(
        FuncBuilder::ENTRY,
        OpKind::RawView {
            root: Root::Cell(esc_cell),
            path: Vec::new(),
            mutable: true,
        },
        raw_i32_ty,
        OriginId(0),
    );
    let en = esc.block();
    let eu = esc.block();
    esc.invoke_effect(
        FuncBuilder::ENTRY,
        ThrowingOpKind::Host {
            payload: host,
            args: Vec::new(),
        },
        OriginId(0),
        BlockTarget::bare(en),
        BlockTarget::bare(eu),
    );
    esc.terminate(en, RTerm::Return(Some(val)));
    esc.effect(
        eu,
        OpKind::CellStore {
            cell: esc_cell,
            v: val,
        },
        OriginId(0),
    );
    esc.terminate(eu, RTerm::Throw(None));
    let esc_func = esc.finish();
    let err = check_invoke_pruning(
        &esc_func,
        &interns,
        &site,
        &empty_table,
        &empty_funcs,
        &empty_live,
        &[],
    )
    .expect_err("witness must reject escaped cell store");
    assert!(
        err.to_string().contains("escaped cell"),
        "unexpected error: {err}"
    );
}

#[test]
fn invoke_pruning_rejects_throwing_sysroot_helper_and_non_throwing_ops() {
    let mut interns = Interns::new();
    interns.intern_type(mk_int_desc(I32, true, 32));
    let bad_sym = interns.intern_str("bstr_utf8_bytes");

    // Non-throwing ops are structurally unrepresentable inside `InvokeOp` at compile time.
    assert!(InvokeOp::try_from_op(crate::jir::repr::Op::effect(
        OriginId(0),
        OpKind::CellAlloc(crate::jir::repr::CellId(0)),
    ))
    .is_err());

    let bad_op = ThrowingOpKind::Call {
        callee: RCallee::Runtime {
            member: bad_sym,
            sysroot: true,
        },
        semantic: CallSemantic::Ordinary,
        args: Vec::new(),
        track_caller: CallerLocation::None,
    };
    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 250,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature::default(),
            arguments: Vec::new(),
            result: I32,
        },
    );
    let entry = FuncBuilder::ENTRY;
    let normal = b.block();
    let unwind = b.block();
    let zero = b.op(
        normal,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        I32,
        OriginId(0),
    );
    b.terminate(
        entry,
        RTerm::Invoke {
            op: Box::new(InvokeOp::effect(OriginId(0), bad_op)),
            normal: BlockTarget::bare(normal),
            unwind: BlockTarget::bare(unwind),
        },
    );
    b.terminate(normal, RTerm::Return(Some(zero)));
    b.terminate(unwind, RTerm::Throw(None));
    let func = b.finish();

    let err = check_invoke_pruning::<Func>(
        &func,
        &interns,
        &[InvokePrunedSite {
            block: entry,
            reason: InvokePruneReason::ProtectedOpCannotThrow,
        }],
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeSet::new(),
        &[],
    )
    .expect_err("throwing sysroot helper op must fail invoke witness check");
    assert!(matches!(err, WitnessFailure::InvokePrune(_)));
}

#[test]
fn vtable_pic_guard_witness_accepts_valid_entries_and_rejects_corrupted_targets() {
    use std::sync::Arc;

    use mires_object::item::{ItemKind, JsName};
    use mires_object::jir::interns::StrId;
    use mires_object::jir::origin::OriginTable;
    use mires_object::jir::semantic::{Body, DirectItemRef, VtableBody, VtableMethod};
    use mires_object::jir::summary::ItemSummary;

    use crate::item::{ItemMap, LinkItem, LinkJir, Linkage};

    let make_item =
        |name: &str, drop_fn: Option<&str>, methods: &[Option<&str>]| -> (JsName, LinkItem) {
            let mut interns = Interns::new();
            let drop_in_place = drop_fn.map(|d| DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 10,
                    },
                    instantiation: 0,
                },
                link_name: interns.intern_str(d),
            });
            let vmethods: Vec<VtableMethod> = methods
                .iter()
                .enumerate()
                .map(|(i, m)| match m {
                    Some(sym) => VtableMethod::Method(DirectItemRef {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 20 + i as u64,
                            },
                            instantiation: 0,
                        },
                        link_name: interns.intern_str(sym),
                    }),
                    None => VtableMethod::Vacant,
                })
                .collect();
            let body = Body::Vtable(VtableBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                concrete: I32,
                trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    DefinitionId {
                        crate_id: 2,
                        local_hash: 99,
                    },
                )),
                drop_in_place,
                size: 4,
                align: std::num::NonZeroU64::new(4).expect("non-zero"),
                methods: vmethods,
            });
            let js_name = JsName::new(name.to_owned());
            let jir = LinkJir::from_decoded(
                ItemSummary::synthetic_available(js_name.clone(), Some(body.item()))
                    .with_kind(ItemKind::Vtable),
                body,
                OriginTable::empty(StrId(0)),
                Arc::new(interns),
            );
            let item = LinkItem {
                name: js_name.clone(),
                kind: ItemKind::Vtable,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: String::new(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            };
            (js_name, item)
        };

    let mut items = BTreeMap::new();
    let (vt_drop, item_drop) = make_item("vt_with_drop", Some("drop_a"), &[Some("fn_a")]);
    let (vt_noop, item_noop) = make_item("vt_noop_drop", None, &[Some("fn_b"), None]);
    items.insert(vt_drop.clone(), item_drop);
    items.insert(vt_noop.clone(), item_noop);

    // Positive: method slot 3, non-empty drop slot 0, and no-op drop slot 0 all pass.
    let valid_batch = [
        VtablePicGuard {
            vtable: vt_drop.clone(),
            slot: 3,
            target: Some(JsName::from("fn_a")),
        },
        VtablePicGuard {
            vtable: vt_drop.clone(),
            slot: 0,
            target: Some(JsName::from("drop_a")),
        },
        VtablePicGuard {
            vtable: vt_noop.clone(),
            slot: 0,
            target: None,
        },
        VtablePicGuard {
            vtable: vt_noop.clone(),
            slot: 3,
            target: Some(JsName::from("fn_b")),
        },
    ];
    assert!(Witness::from(valid_batch[0].clone()).is_renumber_safe());
    assert!(!Witness::from(valid_batch[0].clone()).is_anchored());
    check_vtable_pic_witnesses(&valid_batch, &items).expect("valid VtablePicGuard batch must pass");

    // Negative 1: corrupted method target name.
    assert!(matches!(
        check_vtable_pic_guard(&vt_drop, 3, Some(&JsName::from("fn_wrong")), &items),
        Err(WitnessFailure::VtablePicGuard(_))
    ));
    // Negative 2: corrupted drop target name.
    assert!(matches!(
        check_vtable_pic_guard(&vt_drop, 0, Some(&JsName::from("drop_wrong")), &items),
        Err(WitnessFailure::VtablePicGuard(_))
    ));
    // Negative 3: claiming no-op drop when vtable has a real drop_in_place.
    assert!(matches!(
        check_vtable_pic_guard(&vt_drop, 0, None, &items),
        Err(WitnessFailure::VtablePicGuard(_))
    ));
    // Negative 4: claiming a drop fn when vtable has no drop_in_place.
    assert!(matches!(
        check_vtable_pic_guard(&vt_noop, 0, Some(&JsName::from("drop_a")), &items),
        Err(WitnessFailure::VtablePicGuard(_))
    ));
    // Negative 5: invalid header slots (1, 2), absent method slot (4), and out-of-bounds (9).
    for bad_slot in [1u32, 2, 4, 9] {
        assert!(matches!(
            check_vtable_pic_guard(&vt_noop, bad_slot, Some(&JsName::from("fn_b")), &items),
            Err(WitnessFailure::VtablePicGuard(_))
        ));
    }
    // Negative 6: missing vtable item.
    assert!(matches!(
        check_vtable_pic_guard(
            &JsName::from("vt_missing"),
            3,
            Some(&JsName::from("fn_a")),
            &items
        ),
        Err(WitnessFailure::VtablePicGuard(_))
    ));
    // Negative 7: general fault injection forces rollback even on a valid batch.
    let _fault = ScopedWitnessFault::new("all");
    let err = check_vtable_pic_witnesses(&valid_batch, &items)
        .expect_err("general witness fault injection must reject valid VtablePicGuard batch");
    assert!(matches!(err.cause, WitnessFailure::VtablePicGuard(_)));
}

#[test]
fn witnessed_pass_lifecycle_transitions_close_cleanly() {
    let tbl = table();
    let func = empty();

    // 1. `finish_unchanged` closes cleanly and returns the owned target.
    let epoch = WitnessedPass::begin(func.clone());
    let returned = epoch.finish_unchanged();
    assert_eq!(returned.blocks.len(), func.blocks.len());

    // 2. `finish_and_check` checks recorded closed witnesses and returns target on Ok.
    let mut epoch = WitnessedPass::begin(func.clone());
    epoch.record_closed(ClosedWitness::ConstFold {
        op: CmpOp::Eq,
        ty: I32,
        l: ScalarBits {
            bits: 3,
            bytes: IntBytes::B4,
        },
        r: ScalarBits {
            bits: 3,
            bytes: IntBytes::B4,
        },
        result: true,
    });
    let returned = epoch
        .finish_and_check(|batch, _| check_closed(&batch.closed, &tbl))
        .expect("valid closed witness passes");
    assert_eq!(returned.blocks.len(), func.blocks.len());

    // 3. `abort` discards unchecked witnesses cleanly without panicking.
    let mut epoch = WitnessedPass::begin(func.clone());
    epoch.record_closed(ClosedWitness::ConstFold {
        op: CmpOp::Eq,
        ty: I32,
        l: ScalarBits {
            bits: 3,
            bytes: IntBytes::B4,
        },
        r: ScalarBits {
            bits: 4,
            bytes: IntBytes::B4,
        },
        result: true,
    });
    epoch.abort();

    // 4. `try_step` error path automatically closes the epoch without panicking.
    let err: Result<(WitnessedPass<Func>, ()), &'static str> =
        WitnessedPass::begin(func).try_step(|_, _| Err("step failed"));
    assert_eq!(err.err(), Some("step failed"));
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "WitnessedPass dropped without calling")]
fn witnessed_pass_drop_without_closing_panics_even_when_empty() {
    let _unclosed = WitnessedPass::begin(empty());
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "WitnessedPass dropped without calling")]
fn witnessed_pass_drop_with_unchecked_witnesses_panics() {
    let mut epoch = WitnessedPass::begin(empty());
    epoch.record_closed(ClosedWitness::ConstFold {
        op: CmpOp::Eq,
        ty: I32,
        l: ScalarBits {
            bits: 1,
            bytes: IntBytes::B4,
        },
        r: ScalarBits {
            bits: 1,
            bytes: IntBytes::B4,
        },
        result: true,
    });
}

#[test]
fn numeric_bounds_rejects_unconstrained_index_or_length() {
    const U32: TypeId = TypeId(300);
    const BOOL: TypeId = TypeId(301);
    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(U32, false, 32));
    tbl.insert(mk_bool_desc(BOOL));

    let item = ItemId {
        definition: DefinitionId {
            crate_id: 3,
            local_hash: 1,
        },
        instantiation: 0,
    };
    let mut b = FuncBuilder::new(
        item,
        Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![U32, U32],
            result: U32,
        },
    );
    let e = FuncBuilder::ENTRY;
    let body = b.block();
    let p_idx = b.param(U32, OriginId(0));
    let p_len = b.param(U32, OriginId(0));
    let c3 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 3,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let c8 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 8,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let masked = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l: p_idx,
            r: c3,
            ty: U32,
        },
        U32,
        OriginId(0),
    );
    let len_ge_8 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Ge,
            l: p_len,
            r: c8,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );
    b.terminate(
        e,
        RTerm::Switch {
            scrut: len_ge_8,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(1, body)],
            default: BlockTarget::bare(e),
        },
    );
    b.terminate(body, RTerm::Return(Some(masked)));
    let func = b.finish();

    let bound = NumericBound::try_new(3, 8).expect("3 < 8");
    let mk = |blk, index, length| {
        [AnchoredWitness::BoundsRemoved {
            block: blk,
            index,
            length,
            fact: BoundsFact::Numeric(bound),
        }]
    };

    // Unconstrained operands must fail closed even when `NumericBound` itself is well-formed.
    assert!(check_anchored(&mk(e, p_idx, p_len), &func, &tbl).is_err());
    assert!(check_anchored(&mk(e, c3, p_len), &func, &tbl).is_err());
    assert!(check_anchored(&mk(e, p_idx, c8), &func, &tbl).is_err());
    assert!(check_anchored(&mk(e, masked, p_len), &func, &tbl).is_err());

    // Positive control: `masked <= 3` and dominating `p_len >= 8` verify in `body`.
    assert!(check_anchored(&mk(body, masked, p_len), &func, &tbl).is_ok());
}

#[test]
fn bitmask_rejects_wrong_mask_unrelated_index_and_potentially_zero_len() {
    const U32: TypeId = TypeId(310);
    const BOOL: TypeId = TypeId(311);
    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(U32, false, 32));
    tbl.insert(mk_bool_desc(BOOL));

    let item = ItemId {
        definition: DefinitionId {
            crate_id: 3,
            local_hash: 2,
        },
        instantiation: 0,
    };
    let mut b = FuncBuilder::new(
        item,
        Signature {
            abi: AbiSignature::default(),
            arguments: vec![U32, U32, U32, U32],
            result: U32,
        },
    );
    let e = FuncBuilder::ENTRY;
    let body = b.block();
    let x = b.param(U32, OriginId(0));
    let y = b.param(U32, OriginId(0));
    let len = b.param(U32, OriginId(0));
    let other_len = b.param(U32, OriginId(0));
    let zero = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let one = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let mask_ok = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Sub,
            l: len,
            r: one,
            ty: U32,
        },
        U32,
        OriginId(0),
    );
    let and_ok = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l: x,
            r: mask_ok,
            ty: U32,
        },
        U32,
        OriginId(0),
    );
    let and_wrong_mask = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l: x,
            r: len,
            ty: U32,
        },
        U32,
        OriginId(0),
    );
    let other_nz = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Ne,
            l: other_len,
            r: zero,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );
    let len_nz = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Ne,
            l: len,
            r: zero,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );
    b.effect(
        e,
        OpKind::Assert {
            cond: other_nz,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: other_len,
                index: zero,
            },
            track_caller: CallerLocation::None,
        },
        OriginId(0),
    );
    b.terminate(
        e,
        RTerm::Switch {
            scrut: len_nz,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(1, body)],
            default: BlockTarget::bare(e),
        },
    );
    b.terminate(body, RTerm::Return(Some(and_ok)));
    let func = b.finish();

    // 1. Wrong mask (`x & len` instead of `x & (len - 1)`).
    let wrong_mask = [AnchoredWitness::BoundsRemoved {
        block: body,
        index: and_wrong_mask,
        length: len,
        fact: BoundsFact::Bitmask {
            and_val: and_wrong_mask,
            mask_val: len,
            len_val: len,
            nonzero_guard: Some(GuardSite {
                block: body,
                cond: len_nz,
            }),
        },
    }];
    assert!(check_anchored(&wrong_mask, &func, &tbl).is_err());

    // 2. Unrelated `index` (`y` instead of `and_ok`).
    let unrelated_idx = [AnchoredWitness::BoundsRemoved {
        block: body,
        index: y,
        length: len,
        fact: BoundsFact::Bitmask {
            and_val: and_ok,
            mask_val: mask_ok,
            len_val: len,
            nonzero_guard: Some(GuardSite {
                block: body,
                cond: len_nz,
            }),
        },
    }];
    assert!(check_anchored(&unrelated_idx, &func, &tbl).is_err());

    // 3. Potentially zero `len` with bogus `nonzero_guard` checking `other_len != 0`.
    let bogus_nz = [AnchoredWitness::BoundsRemoved {
        block: e,
        index: and_ok,
        length: len,
        fact: BoundsFact::Bitmask {
            and_val: and_ok,
            mask_val: mask_ok,
            len_val: len,
            nonzero_guard: Some(GuardSite {
                block: e,
                cond: other_nz,
            }),
        },
    }];
    assert!(check_anchored(&bogus_nz, &func, &tbl).is_err());

    // 4. Positive control: `and_ok` with real dominating `len != 0` guard verifies in `body`.
    let valid = [AnchoredWitness::BoundsRemoved {
        block: body,
        index: and_ok,
        length: len,
        fact: BoundsFact::Bitmask {
            and_val: and_ok,
            mask_val: mask_ok,
            len_val: len,
            nonzero_guard: Some(GuardSite {
                block: body,
                cond: len_nz,
            }),
        },
    }];
    assert!(check_anchored(&valid, &func, &tbl).is_ok());
}

#[test]
fn downward_loop_rejects_unrelated_index_and_underflowing_backedge() {
    const U32: TypeId = TypeId(320);
    const BOOL: TypeId = TypeId(321);
    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(U32, false, 32));
    tbl.insert(mk_bool_desc(BOOL));

    let build_loop = |guard_before_dec: bool| {
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 3,
                local_hash: 3,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(
            item,
            Signature {
                abi: AbiSignature::default(),
                arguments: vec![U32, U32, U32],
                result: U32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let pre = b.block();
        let header = b.block();
        let dec_blk = b.block();
        let exit = b.block();
        let init = b.param(U32, OriginId(0));
        let other = b.param(U32, OriginId(0));
        let len = b.param(U32, OriginId(0));
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            OriginId(0),
        );
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            OriginId(0),
        );
        let init_lt_len = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: init,
                r: len,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: init_lt_len,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, pre)],
                default: BlockTarget::bare(exit),
            },
        );
        b.terminate(pre, RTerm::Goto(BlockTarget::new(header, vec![init])));

        let param = b.block_param(header, U32, OriginId(0));
        if guard_before_dec {
            let gt_zero = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Gt,
                    l: param,
                    r: zero,
                    ty: U32,
                },
                BOOL,
                OriginId(0),
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: gt_zero,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, dec_blk)],
                    default: BlockTarget::bare(exit),
                },
            );
        } else {
            b.terminate(header, RTerm::Goto(BlockTarget::bare(dec_blk)));
        }
        let next = b.op(
            dec_blk,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: param,
                r: one,
                ty: U32,
            },
            U32,
            OriginId(0),
        );
        b.terminate(dec_blk, RTerm::Goto(BlockTarget::new(header, vec![next])));
        b.terminate(exit, RTerm::Return(Some(zero)));
        (b.finish(), pre, header, param, other, len, init_lt_len)
    };

    // 1. Underflowing backedge (no `param > 0` guard before `param - 1`) MUST be rejected.
    let (bad_func, bad_pre, bad_hdr, bad_param, _, bad_len, bad_cond) = build_loop(false);
    let underflow_w = [AnchoredWitness::BoundsRemoved {
        block: bad_hdr,
        index: bad_param,
        length: bad_len,
        fact: BoundsFact::DownwardLoop {
            header: bad_hdr,
            param: bad_param,
            guard: GuardSite {
                block: bad_pre,
                cond: bad_cond,
            },
            sub_offset: 0,
            strict: true,
        },
    }];
    assert!(check_anchored(&underflow_w, &bad_func, &tbl).is_err());

    // 2. Guarded loop: valid on `param`, rejected on unrelated `other` or mismatched `sub_offset`.
    let (ok_func, ok_pre, ok_hdr, ok_param, ok_other, ok_len, ok_cond) = build_loop(true);
    let mk_ok = |idx, sub_offset| {
        [AnchoredWitness::BoundsRemoved {
            block: ok_hdr,
            index: idx,
            length: ok_len,
            fact: BoundsFact::DownwardLoop {
                header: ok_hdr,
                param: ok_param,
                guard: GuardSite {
                    block: ok_pre,
                    cond: ok_cond,
                },
                sub_offset,
                strict: true,
            },
        }]
    };
    assert!(check_anchored(&mk_ok(ok_param, 0), &ok_func, &tbl).is_ok());
    assert!(check_anchored(&mk_ok(ok_other, 0), &ok_func, &tbl).is_err());
    assert!(check_anchored(&mk_ok(ok_param, 1), &ok_func, &tbl).is_err());
}

#[test]
fn same_ssa_value_rejects_deref_across_store_and_effectful_call() {
    use crate::analysis::{callgraph, effects};

    const U32: TypeId = TypeId(330);
    const BOOL: TypeId = TypeId(331);
    const MUT_REF_U32: TypeId = TypeId(332);

    let mut interns = Interns::new();
    interns.intern_type(mk_int_desc(U32, false, 32));
    interns.intern_type(mk_bool_desc(BOOL));
    interns.intern_type(TypeDescriptor {
        id: MUT_REF_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js_facts(MUT_REF_U32, None),
    });
    let callee_sym = interns.intern_str("helper_readonly");
    let callee_item = ItemId {
        definition: DefinitionId {
            crate_id: 3,
            local_hash: 331,
        },
        instantiation: 0,
    };

    let mut hb = FuncBuilder::new(
        callee_item,
        Signature {
            abi: AbiSignature::default(),
            arguments: Vec::new(),
            result: U32,
        },
    );
    let hz = hb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    hb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(hz)));
    let helper_func = hb.finish();

    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    let mut interns_map: BTreeMap<JsName, &Interns> = BTreeMap::new();
    funcs.insert(JsName::from("helper_readonly"), Ok(helper_func));
    interns_map.insert(JsName::from("helper_readonly"), &interns);
    let cg = callgraph::build(&funcs, &interns_map);
    let summaries = effects::compute(&funcs, &interns_map, &cg);

    let item = ItemId {
        definition: DefinitionId {
            crate_id: 3,
            local_hash: 330,
        },
        instantiation: 0,
    };
    let build_deref = |intervene: u8| {
        let mut b = FuncBuilder::new(
            item,
            Signature {
                abi: AbiSignature::default(),
                arguments: vec![MUT_REF_U32, U32, U32],
                result: U32,
            },
        );
        let e = FuncBuilder::ENTRY;
        let ptr = b.param(MUT_REF_U32, OriginId(0));
        let len = b.param(U32, OriginId(0));
        let new_val = b.param(U32, OriginId(0));
        let v1 = b.op(e, OpKind::Deref(ptr), U32, OriginId(0));
        let cmp = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: v1,
                r: len,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );
        b.effect(
            e,
            OpKind::Assert {
                cond: cmp,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: len,
                    index: v1,
                },
                track_caller: CallerLocation::None,
            },
            OriginId(0),
        );
        match intervene {
            1 => b.effect(e, OpKind::StoreThrough { ptr, v: new_val }, OriginId(0)),
            2 => {
                let _ = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: callee_item,
                            link_name: callee_sym,
                        },
                        semantic: CallSemantic::Ordinary,
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                    },
                    U32,
                    OriginId(0),
                );
            }
            _ => {}
        }
        let v2 = b.op(e, OpKind::Deref(ptr), U32, OriginId(0));
        b.terminate(e, RTerm::Return(Some(v2)));
        let w = [AnchoredWitness::BoundsRemoved {
            block: e,
            index: v2,
            length: len,
            fact: BoundsFact::Dominating {
                guard: GuardSite {
                    block: e,
                    cond: cmp,
                },
                offset_index: 0,
                offset_fact: 0,
                strict: true,
            },
        }];
        (b.finish(), w)
    };

    // Intervening `StoreThrough` to `ptr` invalidates `same_ssa_value(v1, v2)`.
    let (f_store, w_store) = build_deref(1);
    assert!(check_anchored_with_effects(
        &w_store,
        &f_store,
        &interns.types,
        Some(&interns),
        None,
        Some(&summaries),
    )
    .is_err());

    // Intervening direct call fails closed without `EffectsSummaries`, passes with read-only summary.
    let (f_call, w_call) = build_deref(2);
    assert!(check_anchored_with_effects(
        &w_call,
        &f_call,
        &interns.types,
        Some(&interns),
        None,
        None,
    )
    .is_err());
    assert!(check_anchored_with_effects(
        &w_call,
        &f_call,
        &interns.types,
        Some(&interns),
        None,
        Some(&summaries),
    )
    .is_ok());
}

#[test]
fn same_ssa_value_rejects_cell_load_across_cell_store() {
    const U32: TypeId = TypeId(335);
    const BOOL: TypeId = TypeId(336);
    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(U32, false, 32));
    tbl.insert(mk_bool_desc(BOOL));

    let item = ItemId {
        definition: DefinitionId {
            crate_id: 3,
            local_hash: 335,
        },
        instantiation: 0,
    };
    let build_cell = |overwrite_same: bool| {
        let mut b = FuncBuilder::new(
            item,
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![U32, U32],
                result: U32,
            },
        );
        let e = FuncBuilder::ENTRY;
        let x = b.param(U32, OriginId(0));
        let len = b.param(U32, OriginId(0));
        let c1 = b.cell(U32, false, OriginId(0));
        let c2 = b.cell(U32, false, OriginId(0));
        b.effect(e, OpKind::CellAlloc(c1), OriginId(0));
        b.effect(e, OpKind::CellAlloc(c2), OriginId(0));
        b.effect(e, OpKind::CellStore { cell: c1, v: x }, OriginId(0));
        let l1 = b.op(e, OpKind::CellLoad(c1), U32, OriginId(0));
        let cmp = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: l1,
                r: len,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );
        b.effect(
            e,
            OpKind::Assert {
                cond: cmp,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: len,
                    index: l1,
                },
                track_caller: CallerLocation::None,
            },
            OriginId(0),
        );
        let target_cell = if overwrite_same { c1 } else { c2 };
        b.effect(
            e,
            OpKind::CellStore {
                cell: target_cell,
                v: len,
            },
            OriginId(0),
        );
        let l2 = b.op(e, OpKind::CellLoad(c1), U32, OriginId(0));
        b.terminate(e, RTerm::Return(Some(l2)));
        let w = [AnchoredWitness::BoundsRemoved {
            block: e,
            index: l2,
            length: len,
            fact: BoundsFact::Dominating {
                guard: GuardSite {
                    block: e,
                    cond: cmp,
                },
                offset_index: 0,
                offset_fact: 0,
                strict: true,
            },
        }];
        (b.finish(), w)
    };
    let (f_same, w_same) = build_cell(true);
    assert!(check_anchored(&w_same, &f_same, &tbl).is_err());
    let (f_other, w_other) = build_cell(false);
    assert!(check_anchored(&w_other, &f_other, &tbl).is_ok());
}

fn mk_vec_u32_test_table(
    u32_ty: TypeId,
    bool_ty: TypeId,
    vec_ty: TypeId,
    ref_vec_ty: TypeId,
    mut_ref_vec_ty: TypeId,
    unit_ty: TypeId,
) -> TypeTable {
    use crate::jir::types::{
        AdtKind, HeapAllocator, NominalAbi, PinnedBoundary, StructCandidate, StructMeta,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::StrId;

    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(u32_ty, false, 32));
    tbl.insert(mk_bool_desc(bool_ty));
    tbl.insert(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::MIN),
        js: mk_js_facts(unit_ty, None),
    });
    tbl.insert(TypeDescriptor {
        id: vec_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 342,
            },
            args: vec![u32_ty],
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
        js: JsFacts::plain(vec_ty),
    });
    for (id, mutable) in [(ref_vec_ty, false), (mut_ref_vec_ty, true)] {
        tbl.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee: vec_ty,
                mutable,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: mk_js_facts(id, None),
        });
    }
    tbl
}

#[test]
fn same_length_value_rejects_distinct_local_vec_cells_and_with_capacity() {
    use crate::jir::semantic::StandardOperation;

    const U32: TypeId = TypeId(340);
    const BOOL: TypeId = TypeId(341);
    const VEC_U32: TypeId = TypeId(342);
    const REF_VEC_U32: TypeId = TypeId(343);
    const MUT_REF_VEC_U32: TypeId = TypeId(344);
    const UNIT: TypeId = TypeId(345);

    let tbl = mk_vec_u32_test_table(U32, BOOL, VEC_U32, REF_VEC_U32, MUT_REF_VEC_U32, UNIT);
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 3,
            local_hash: 340,
        },
        instantiation: 0,
    };
    let mut b = FuncBuilder::new(
        item,
        Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![U32, U32],
            result: U32,
        },
    );
    let e = FuncBuilder::ENTRY;
    let idx = b.param(U32, OriginId(0));
    let n = b.param(U32, OriginId(0));
    let zero = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let c_a = b.cell(VEC_U32, true, OriginId(0));
    let c_b = b.cell(VEC_U32, true, OriginId(0));
    let c_init = b.cell(VEC_U32, true, OriginId(0));
    for c in [c_a, c_b, c_init] {
        b.effect(e, OpKind::CellAlloc(c), OriginId(0));
    }

    let std_call = |b: &mut FuncBuilder, op: StandardOperation, args: Vec<ValueId>, ty: TypeId| {
        b.op(
            e,
            OpKind::Call {
                callee: RCallee::Nop,
                semantic: CallSemantic::Standard(op),
                args,
                track_caller: CallerLocation::None,
            },
            ty,
            OriginId(0),
        )
    };
    let vec_cap = std_call(&mut b, StandardOperation::VecWithCapacity, vec![n], VEC_U32);
    let vec_empty = std_call(&mut b, StandardOperation::VecNew, Vec::new(), VEC_U32);
    let vec_from_elem = std_call(
        &mut b,
        StandardOperation::VecFromElem,
        vec![zero, n],
        VEC_U32,
    );
    b.effect(
        e,
        OpKind::CellStore {
            cell: c_a,
            v: vec_cap,
        },
        OriginId(0),
    );
    b.effect(
        e,
        OpKind::CellStore {
            cell: c_b,
            v: vec_empty,
        },
        OriginId(0),
    );
    b.effect(
        e,
        OpKind::CellStore {
            cell: c_init,
            v: vec_from_elem,
        },
        OriginId(0),
    );

    let borrow_cell = |b: &mut FuncBuilder, cell, mutable, ty| {
        b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable,
            },
            ty,
            OriginId(0),
        )
    };
    let ref_a = borrow_cell(&mut b, c_a, false, REF_VEC_U32);
    let ref_b = borrow_cell(&mut b, c_b, false, REF_VEC_U32);
    let ref_init = borrow_cell(&mut b, c_init, false, REF_VEC_U32);
    let mut_ref_a = borrow_cell(&mut b, c_a, true, MUT_REF_VEC_U32);

    let len_a_before = std_call(&mut b, StandardOperation::VecLen, vec![ref_a], U32);
    let _push = std_call(
        &mut b,
        StandardOperation::VecPush,
        vec![mut_ref_a, zero],
        UNIT,
    );
    let len_a_after = std_call(&mut b, StandardOperation::VecLen, vec![ref_a], U32);
    let len_b = std_call(&mut b, StandardOperation::VecLen, vec![ref_b], U32);
    let len_init = std_call(&mut b, StandardOperation::VecLen, vec![ref_init], U32);

    let mk_lt = |b: &mut FuncBuilder, r: ValueId| {
        let cond = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: idx,
                r,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );
        b.effect(
            e,
            OpKind::Assert {
                cond,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: r,
                    index: idx,
                },
                track_caller: CallerLocation::None,
            },
            OriginId(0),
        );
        cond
    };
    let cmp_idx_n = mk_lt(&mut b, n);
    let cmp_idx_a_before = mk_lt(&mut b, len_a_before);
    let cmp_idx_a_after = mk_lt(&mut b, len_a_after);
    let cmp_idx_init = mk_lt(&mut b, len_init);
    b.terminate(e, RTerm::Return(Some(len_init)));
    let func = b.finish();

    let mk = |guard_cond, site_len| {
        [AnchoredWitness::BoundsRemoved {
            block: e,
            index: idx,
            length: site_len,
            fact: BoundsFact::Dominating {
                guard: GuardSite {
                    block: e,
                    cond: guard_cond,
                },
                offset_index: 0,
                offset_fact: 0,
                strict: true,
            },
        }]
    };

    // 1. Distinct local Vec cells MUST NOT unify (`c_a` vs `c_b`, `c_init` vs `c_b`).
    assert!(check_anchored(&mk(cmp_idx_a_after, len_b), &func, &tbl).is_err());
    assert!(check_anchored(&mk(cmp_idx_init, len_b), &func, &tbl).is_err());

    // 2. `Vec::with_capacity(n)` has length 0, NOT `n`.
    assert!(check_anchored(&mk(cmp_idx_n, len_a_before), &func, &tbl).is_err());

    // 3. Reversed push direction (`len_a_after` does NOT bound `len_a_before`).
    assert!(check_anchored(&mk(cmp_idx_a_after, len_a_before), &func, &tbl).is_err());

    // 4. Positive controls: forward push (`len_a_before <= len_a_after`) and `VecFromElem(0, n)`.
    assert!(check_anchored(&mk(cmp_idx_a_before, len_a_after), &func, &tbl).is_ok());
    assert!(check_anchored(&mk(cmp_idx_n, len_init), &func, &tbl).is_ok());
}

#[test]
fn dominating_switch_arm_rejects_bool_false_and_oversized_offsets() {
    const U32: TypeId = TypeId(350);
    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(U32, false, 32));

    let item = ItemId {
        definition: DefinitionId {
            crate_id: 3,
            local_hash: 350,
        },
        instantiation: 0,
    };
    let mut b = FuncBuilder::new(
        item,
        Signature {
            abi: AbiSignature::default(),
            arguments: vec![U32],
            result: U32,
        },
    );
    let e = FuncBuilder::ENTRY;
    let zero_arm = b.block();
    let nz_arm = b.block();
    let four_arm = b.block();
    let len = b.param(U32, OriginId(0));
    let c0 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let c2 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 2,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let c3 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 3,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let c5 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 5,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    b.terminate(
        e,
        RTerm::Switch {
            scrut: len,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, zero_arm), SwitchCase::bare(4, four_arm)],
            default: BlockTarget::bare(nz_arm),
        },
    );
    b.terminate(zero_arm, RTerm::Return(Some(c0)));
    b.terminate(four_arm, RTerm::Return(Some(c3)));
    b.terminate(nz_arm, RTerm::Return(Some(c2)));
    let func = b.finish();

    let mk = |blk, index, oi, of, strict| {
        [AnchoredWitness::BoundsRemoved {
            block: blk,
            index,
            length: len,
            fact: BoundsFact::Dominating {
                guard: GuardSite {
                    block: blk,
                    cond: len,
                },
                offset_index: oi,
                offset_fact: of,
                strict,
            },
        }]
    };

    // `case 0` (`len == 0`) must NEVER certify any bounds check.
    assert!(check_anchored(&mk(zero_arm, c0, 0, 0, true), &func, &tbl).is_err());
    // `case 4` (`IntCase`) must reject `offset_fact = 6 > 4` and strict mode.
    assert!(check_anchored(&mk(four_arm, c5, 5, 6, false), &func, &tbl).is_err());
    assert!(check_anchored(&mk(four_arm, c3, 3, 4, true), &func, &tbl).is_err());
    // Positive control: `case 4` certifies `3 < 4 <= len`.
    assert!(check_anchored(&mk(four_arm, c3, 3, 4, false), &func, &tbl).is_ok());

    // Separate `Switch(len)` with `[0 -> zero_arm], default -> nz_arm` (`Bool(true)` = `len >= 1`).
    let mut b2 = FuncBuilder::new(
        item,
        Signature {
            abi: AbiSignature::default(),
            arguments: vec![U32],
            result: U32,
        },
    );
    let e2 = FuncBuilder::ENTRY;
    let z2 = b2.block();
    let nz2 = b2.block();
    let len2 = b2.param(U32, OriginId(0));
    let k0 = b2.op(
        e2,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let k2 = b2.op(
        e2,
        OpKind::Const(ConstTree::Scalar {
            bits: 2,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    b2.terminate(
        e2,
        RTerm::Switch {
            scrut: len2,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, z2)],
            default: BlockTarget::bare(nz2),
        },
    );
    b2.terminate(z2, RTerm::Return(Some(k0)));
    b2.terminate(nz2, RTerm::Return(Some(k2)));
    let func2 = b2.finish();

    let mk2 = |blk, index, oi, of, strict| {
        [AnchoredWitness::BoundsRemoved {
            block: blk,
            index,
            length: len2,
            fact: BoundsFact::Dominating {
                guard: GuardSite {
                    block: blk,
                    cond: len2,
                },
                offset_index: oi,
                offset_fact: of,
                strict,
            },
        }]
    };
    assert!(check_anchored(&mk2(nz2, k2, 2, 2, true), &func2, &tbl).is_err());
    assert!(check_anchored(&mk2(nz2, k0, 0, 0, true), &func2, &tbl).is_ok());
}

#[test]
fn invoke_pruning_independent_verifier_rejects_direct_and_transitive_throwing_callees() {
    use std::sync::Arc;

    use mires_object::item::ItemKind;
    use mires_object::jir::interns::StrId;
    use mires_object::jir::origin::OriginTable;
    use mires_object::jir::semantic::{Body, BodySemantic, FnBody};
    use mires_object::jir::summary::ItemSummary;

    use crate::item::{ItemMap, LinkItem, LinkJir, Linkage};

    let mut interns = Interns::new();
    interns.intern_type(mk_int_desc(I32, true, 32));
    let sym_throws = interns.intern_str("callee_throws");
    let sym_wrapper = interns.intern_str("callee_wrapper");
    let sym_even = interns.intern_str("mutrec_even");
    let sym_odd = interns.intern_str("mutrec_odd");
    let shared_interns = Arc::new(interns);

    let sig = Signature {
        abi: AbiSignature::default(),
        arguments: Vec::new(),
        result: I32,
    };
    let mk_item_id = |hash| ItemId {
        definition: DefinitionId {
            crate_id: 4,
            local_hash: hash,
        },
        instantiation: 0,
    };
    let id_throws = mk_item_id(1);
    let id_wrapper = mk_item_id(2);
    let id_even = mk_item_id(3);
    let id_odd = mk_item_id(4);
    let id_caller = mk_item_id(5);

    let mk_link_item = |name: &str, item_id: ItemId| -> (JsName, LinkItem) {
        let js_name = JsName::new(name.to_owned());
        let body = Body::Function(FnBody {
            item: item_id,
            locals: Default::default(),
            blocks: Default::default(),
            semantic: BodySemantic::Ordinary,
            signature: sig.clone(),
        });
        let jir = LinkJir::from_decoded(
            ItemSummary::synthetic_available(js_name.clone(), Some(item_id))
                .with_kind(ItemKind::Fn),
            body,
            OriginTable::empty(StrId(0)),
            Arc::clone(&shared_interns),
        );
        let li = LinkItem {
            name: js_name.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: String::new(),
            crate_name: String::new(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir,
        };
        (js_name, li)
    };

    // 1. `callee_throws`: executes `RTerm::Throw(None)`.
    let mut b_throws = FuncBuilder::new(id_throws, sig.clone());
    b_throws.terminate(FuncBuilder::ENTRY, RTerm::Throw(None));
    let f_throws = b_throws.finish();

    // 2. `callee_wrapper`: calls `callee_throws` transitively.
    let mut b_wrap = FuncBuilder::new(id_wrapper, sig.clone());
    let r_wrap = b_wrap.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: id_throws,
                link_name: sym_throws,
            },
            semantic: CallSemantic::Ordinary,
            args: Vec::new(),
            track_caller: CallerLocation::None,
        },
        I32,
        OriginId(0),
    );
    b_wrap.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r_wrap)));
    let f_wrap = b_wrap.finish();

    // 3. `mutrec_even` <-> `mutrec_odd`: mutually recursive, neither can throw.
    let mut b_even = FuncBuilder::new(id_even, sig.clone());
    let r_even = b_even.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: id_odd,
                link_name: sym_odd,
            },
            semantic: CallSemantic::Ordinary,
            args: Vec::new(),
            track_caller: CallerLocation::None,
        },
        I32,
        OriginId(0),
    );
    b_even.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r_even)));
    let f_even = b_even.finish();

    let mut b_odd = FuncBuilder::new(id_odd, sig.clone());
    let r_odd = b_odd.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: id_even,
                link_name: sym_even,
            },
            semantic: CallSemantic::Ordinary,
            args: Vec::new(),
            track_caller: CallerLocation::None,
        },
        I32,
        OriginId(0),
    );
    b_odd.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r_odd)));
    let f_odd = b_odd.finish();

    let build_caller = |callee_id: ItemId, callee_sym: StrId| {
        let mut bc = FuncBuilder::new(id_caller, sig.clone());
        let normal = bc.block();
        let unwind = bc.block();
        bc.invoke_effect(
            FuncBuilder::ENTRY,
            ThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: callee_id,
                    link_name: callee_sym,
                },
                semantic: CallSemantic::Ordinary,
                args: Vec::new(),
                track_caller: CallerLocation::None,
            },
            OriginId(0),
            BlockTarget::bare(normal),
            BlockTarget::bare(unwind),
        );
        let zero = bc.op(
            normal,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            I32,
            OriginId(0),
        );
        bc.terminate(normal, RTerm::Return(Some(zero)));
        bc.terminate(unwind, RTerm::Throw(None));
        bc.finish()
    };

    let mut table = BTreeMap::new();
    let mut pre_funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    let mut live = BTreeSet::new();
    for (name, id, func) in [
        ("callee_throws", id_throws, f_throws),
        ("callee_wrapper", id_wrapper, f_wrap),
        ("mutrec_even", id_even, f_even),
        ("mutrec_odd", id_odd, f_odd),
    ] {
        let (js_name, li) = mk_link_item(name, id);
        table.insert(js_name.clone(), li);
        pre_funcs.insert(js_name.clone(), Ok(func));
        live.insert(js_name);
    }

    let site = [InvokePrunedSite {
        block: FuncBuilder::ENTRY,
        reason: InvokePruneReason::ProtectedOpCannotThrow,
    }];

    // Direct throwing callee MUST fail.
    let caller_direct = build_caller(id_throws, sym_throws);
    assert!(check_invoke_pruning(
        &caller_direct,
        &shared_interns,
        &site,
        &table,
        &pre_funcs,
        &live,
        &[],
    )
    .is_err());

    // Transitive throwing callee MUST fail.
    let caller_trans = build_caller(id_wrapper, sym_wrapper);
    assert!(check_invoke_pruning(
        &caller_trans,
        &shared_interns,
        &site,
        &table,
        &pre_funcs,
        &live,
        &[],
    )
    .is_err());

    // Positive control: mutually recursive non-throwing cycle MUST pass.
    let caller_mutrec = build_caller(id_even, sym_even);
    assert!(check_invoke_pruning(
        &caller_mutrec,
        &shared_interns,
        &site,
        &table,
        &pre_funcs,
        &live,
        &[],
    )
    .is_ok());
}

#[test]
fn native_rc_vec_len_preservation_and_non_noop_drop_rejection() {
    use mires_jir_ssa::repr::{
        Carrier, CarrierPolicy, NativeRcAction, NativeRcMeta, NativeRcOp, NativeRcPointeeShape,
        NativeRcTier,
    };

    const U32: TypeId = TypeId(20);
    const BOOL: TypeId = TypeId(21);
    const VEC_U32: TypeId = TypeId(22);
    const REF_VEC_U32: TypeId = TypeId(23);
    const MUT_REF_VEC_U32: TypeId = TypeId(24);
    const UNIT: TypeId = TypeId(25);

    let tbl = mk_vec_u32_test_table(U32, BOOL, VEC_U32, REF_VEC_U32, MUT_REF_VEC_U32, UNIT);
    let rc_policy = CarrierPolicy::BASELINE.with(Carrier::NativeRc);
    let counted = NativeRcTier::Counted {
        count_observed: true,
        needs_raw_map: false,
    };
    let build = |rc_op: NativeRcOp| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 901,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![MUT_REF_VEC_U32, U32],
                result: U32,
            },
        );
        let e = FuncBuilder::ENTRY;
        let vref = b.param(MUT_REF_VEC_U32, OriginId(0));
        let rc_arg = b.param(U32, OriginId(0));
        let c1 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            OriginId(0),
        );
        let c2 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            OriginId(0),
        );
        let len1 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Nop,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
                args: vec![vref],
                track_caller: CallerLocation::None,
            },
            U32,
            OriginId(0),
        );
        let cond = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: c2,
                r: len1,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );
        b.effect(
            e,
            OpKind::Assert {
                cond,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: len1,
                    index: c2,
                },
                track_caller: CallerLocation::None,
            },
            OriginId(0),
        );
        if rc_op.produces_value() == Some(true) {
            let _rc_res = b.op(e, OpKind::NativeRc(Box::new(rc_op)), U32, OriginId(0));
        } else {
            b.effect(e, OpKind::NativeRc(Box::new(rc_op)), OriginId(0));
        }
        let len2 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Nop,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
                args: vec![vref],
                track_caller: CallerLocation::None,
            },
            U32,
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(Some(len2)));
        let func = b.finish();
        func.verify_carriers(&tbl, rc_policy)
            .expect("func verifies");
        let w_num = AnchoredWitness::BoundsRemoved {
            block: e,
            index: c1,
            length: len2,
            fact: BoundsFact::Numeric(NumericBound::try_new(1, 3).unwrap()),
        };
        let w_dom = AnchoredWitness::BoundsRemoved {
            block: e,
            index: c1,
            length: len2,
            fact: BoundsFact::Dominating {
                guard: GuardSite { block: e, cond },
                offset_index: 1,
                offset_fact: 2,
                strict: true,
            },
        };
        (func, w_num, w_dom, rc_arg)
    };

    // Clone and drop_is_noop Drop preserve both AnyWrite (Numeric) and VecOrSliceLen (Dominating).
    for rc_op in [
        NativeRcOp {
            meta: NativeRcMeta {
                handle_ty: Some(U32),
                pointee_ty: U32,
                tier: counted,
                pointee: NativeRcPointeeShape::Sized,
                drop_is_noop: false,
                ephemeral_weak: false,
            },
            action: NativeRcAction::Clone { recv: ValueId(1) },
        },
        NativeRcOp {
            meta: NativeRcMeta {
                handle_ty: Some(U32),
                pointee_ty: U32,
                tier: counted,
                pointee: NativeRcPointeeShape::Sized,
                drop_is_noop: true,
                ephemeral_weak: false,
            },
            action: NativeRcAction::Drop { recv: ValueId(1) },
        },
    ] {
        let (func, w_num, w_dom, _) = build(rc_op);
        assert!(
            w_num.check(&func, &tbl).is_ok(),
            "length-preserving NativeRc op must pass Numeric witness check"
        );
        assert!(
            w_dom.check(&func, &tbl).is_ok(),
            "length-preserving NativeRc op must pass Dominating VecLen witness check"
        );
    }

    // Non-noop NativeRc::Drop can run arbitrary Drop::drop glue and MUST be rejected on both.
    let (func_bad, w_num_bad, w_dom_bad, _) = build(NativeRcOp {
        meta: NativeRcMeta {
            handle_ty: Some(U32),
            pointee_ty: U32,
            tier: counted,
            pointee: NativeRcPointeeShape::Sized,
            drop_is_noop: false,
            ephemeral_weak: false,
        },
        action: NativeRcAction::Drop { recv: ValueId(1) },
    });
    assert!(
        w_num_bad.check(&func_bad, &tbl).is_err(),
        "non-noop NativeRc::Drop must NOT pass Numeric witness check"
    );
    assert!(
        w_dom_bad.check(&func_bad, &tbl).is_err(),
        "non-noop NativeRc::Drop must NOT be assumed to preserve Vec length"
    );
}

fn mk_pair_enum_interns(
    u32_ty: TypeId,
    bool_ty: TypeId,
    enum_ty: TypeId,
    pair_ty: TypeId,
    mut_ref_pair: TypeId,
    mut_ref_enum: TypeId,
    ref_u32: TypeId,
) -> Interns {
    use mires_object::jir::types::{
        AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, NominalAbi, PinnedBoundary,
        StructMeta, VariantDescriptor,
    };

    let mut interns = Interns::new();
    let f0_name = interns.intern_str("f0");
    let f1_name = interns.intern_str("f1");
    let v0_name = interns.intern_str("A");
    let v1_name = interns.intern_str("B");
    let enum_name = interns.intern_str("MyEnum");
    let pair_name = interns.intern_str("Pair");

    interns.types.insert(mk_int_desc(u32_ty, false, 32));
    interns.types.insert(mk_bool_desc(bool_ty));
    interns.types.insert(TypeDescriptor {
        id: enum_ty,
        name: Some(enum_name),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 910,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    VariantDescriptor {
                        name: v0_name,
                        logical_discr: 0,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: u32_ty,
                            offset: 0,
                        }]),
                    },
                    VariantDescriptor {
                        name: v1_name,
                        logical_discr: 1,
                        fields: mires_object::index_vec::IndexVec::new(),
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js_facts(enum_ty, None),
    });
    interns.types.insert(TypeDescriptor {
        id: pair_ty,
        name: Some(pair_name),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 911,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: pair_name,
                fields: mires_object::index_vec::IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f0_name),
                        ty: u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f1_name),
                        ty: enum_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js_facts(pair_ty, None),
    });
    for (id, pointee, mutable) in [
        (mut_ref_pair, pair_ty, true),
        (mut_ref_enum, enum_ty, true),
        (ref_u32, u32_ty, false),
    ] {
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: mk_js_facts(id, None),
        });
    }
    interns
}

#[test]
fn set_discriminant_disjoint_place_rejects_aliasing_and_allows_disjoint() {
    const U32: TypeId = TypeId(30);
    const BOOL: TypeId = TypeId(31);
    const ENUM_TY: TypeId = TypeId(32);
    const PAIR_TY: TypeId = TypeId(33);
    const MUT_REF_PAIR: TypeId = TypeId(34);
    const MUT_REF_ENUM: TypeId = TypeId(35);
    const REF_U32: TypeId = TypeId(36);

    let interns = mk_pair_enum_interns(
        U32,
        BOOL,
        ENUM_TY,
        PAIR_TY,
        MUT_REF_PAIR,
        MUT_REF_ENUM,
        REF_U32,
    );

    let build = |alias_same_place: bool| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 912,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![MUT_REF_PAIR],
                result: U32,
            },
        );
        let e = FuncBuilder::ENTRY;
        let pair_ref = b.param(MUT_REF_PAIR, OriginId(0));
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            OriginId(0),
        );
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            OriginId(0),
        );
        let (v1, read_ptr) = if alias_same_place {
            let ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(pair_ref),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: ENUM_TY,
                        },
                    ],
                    mutable: false,
                },
                MUT_REF_ENUM,
                OriginId(0),
            );
            let e_val = b.op(e, OpKind::Deref(ptr), ENUM_TY, OriginId(0));
            let discr = b.op(e, OpKind::Discriminant(e_val), U32, OriginId(0));
            (discr, ptr)
        } else {
            let ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(pair_ref),
                    path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                    mutable: false,
                },
                REF_U32,
                OriginId(0),
            );
            let val = b.op(e, OpKind::Deref(ptr), U32, OriginId(0));
            (val, ptr)
        };
        let cond = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: one,
                r: v1,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );
        b.effect(
            e,
            OpKind::Assert {
                cond,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: v1,
                    index: one,
                },
                track_caller: CallerLocation::None,
            },
            OriginId(0),
        );
        let enum_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(pair_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 1,
                        ty: ENUM_TY,
                    },
                ],
                mutable: true,
            },
            MUT_REF_ENUM,
            OriginId(0),
        );
        let enum_val = b.op(e, OpKind::Deref(enum_ref), ENUM_TY, OriginId(0));
        b.effect(
            e,
            OpKind::SetDiscriminant {
                base: enum_val,
                variant: 1,
            },
            OriginId(0),
        );
        let v2 = if alias_same_place {
            let e_val2 = b.op(e, OpKind::Deref(read_ptr), ENUM_TY, OriginId(0));
            b.op(e, OpKind::Discriminant(e_val2), U32, OriginId(0))
        } else {
            b.op(e, OpKind::Deref(read_ptr), U32, OriginId(0))
        };
        b.terminate(e, RTerm::Return(Some(v2)));
        let func = b.finish();
        func.verify(&interns.types).expect("func verifies");
        let w = AnchoredWitness::BoundsRemoved {
            block: e,
            index: zero,
            length: v2,
            fact: BoundsFact::Numeric(NumericBound::try_new(0, 2).unwrap()),
        };
        (func, w)
    };

    let (func_alias, w_alias) = build(true);
    assert!(
        check_anchored_with_all_facts(
            &[w_alias],
            &func_alias,
            &interns.types,
            Some(&interns),
            None,
            None,
            None
        )
        .is_err(),
        "SetDiscriminant on the same enum place MUST invalidate Deref equivalence"
    );

    let (func_disjoint, w_disjoint) = build(false);
    assert!(
        check_anchored_with_all_facts(
            &[w_disjoint],
            &func_disjoint,
            &interns.types,
            Some(&interns),
            None,
            None,
            None
        )
        .is_ok(),
        "SetDiscriminant on disjoint struct field f1 must preserve read of field f0"
    );
}

#[test]
fn cell_alloc_on_entry_param_with_inner_deref_is_rejected() {
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, NominalAbi, PinnedBoundary, StructMeta,
    };

    const U32: TypeId = TypeId(40);
    const BOOL: TypeId = TypeId(41);
    const VEC_U32: TypeId = TypeId(42);
    const REF_VEC_U32: TypeId = TypeId(43);
    const MUT_REF_VEC_U32: TypeId = TypeId(44);
    const UNIT: TypeId = TypeId(45);
    const HOLDER_TY: TypeId = TypeId(46);
    const REF_HOLDER: TypeId = TypeId(47);
    const REF_MUT_REF_VEC_U32: TypeId = TypeId(48);

    let mut interns = Interns::new();
    interns.types = mk_vec_u32_test_table(U32, BOOL, VEC_U32, REF_VEC_U32, MUT_REF_VEC_U32, UNIT);
    let holder_name = interns.intern_str("Holder");
    let ptr_name = interns.intern_str("ptr");
    interns.types.insert(TypeDescriptor {
        id: HOLDER_TY,
        name: Some(holder_name),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 920,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: holder_name,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(ptr_name),
                    ty: MUT_REF_VEC_U32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js_facts(HOLDER_TY, None),
    });
    interns.types.insert(TypeDescriptor {
        id: REF_HOLDER,
        name: None,
        kind: TypeKind::Reference {
            pointee: HOLDER_TY,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js_facts(REF_HOLDER, None),
    });
    interns.types.insert(TypeDescriptor {
        id: REF_MUT_REF_VEC_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: MUT_REF_VEC_U32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_js_facts(REF_MUT_REF_VEC_U32, None),
    });

    let build = |use_inner_deref: bool| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 921,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![if use_inner_deref {
                    REF_HOLDER
                } else {
                    MUT_REF_VEC_U32
                }],
                result: U32,
            },
        );
        let e = FuncBuilder::ENTRY;
        let p0 = b.param(
            if use_inner_deref {
                REF_HOLDER
            } else {
                MUT_REF_VEC_U32
            },
            OriginId(0),
        );
        let c1 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            OriginId(0),
        );
        let c2 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            OriginId(0),
        );
        let escaped_cell = b.cell(VEC_U32, true, OriginId(0));
        let vec_ref = if use_inner_deref {
            let field_ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p0),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: MUT_REF_VEC_U32,
                        },
                    ],
                    mutable: false,
                },
                REF_MUT_REF_VEC_U32,
                OriginId(0),
            );
            b.op(e, OpKind::Deref(field_ptr), MUT_REF_VEC_U32, OriginId(0))
        } else {
            p0
        };
        let len1 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Nop,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
                args: vec![vec_ref],
                track_caller: CallerLocation::None,
            },
            U32,
            OriginId(0),
        );
        let cond = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: c2,
                r: len1,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );
        b.effect(
            e,
            OpKind::Assert {
                cond,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: len1,
                    index: c2,
                },
                track_caller: CallerLocation::None,
            },
            OriginId(0),
        );
        // Escape `escaped_cell` via a BorrowView, then re-allocate it with `CellAlloc`.
        b.effect(e, OpKind::CellAlloc(escaped_cell), OriginId(0));
        let _esc = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(escaped_cell),
                path: Vec::new(),
                mutable: true,
            },
            MUT_REF_VEC_U32,
            OriginId(0),
        );
        let len2 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Nop,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
                args: vec![vec_ref],
                track_caller: CallerLocation::None,
            },
            U32,
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(Some(len2)));
        let func = b.finish();
        func.verify(&interns.types).expect("func verifies");
        let w = AnchoredWitness::BoundsRemoved {
            block: e,
            index: c1,
            length: len2,
            fact: BoundsFact::Dominating {
                guard: GuardSite { block: e, cond },
                offset_index: 1,
                offset_fact: 2,
                strict: true,
            },
        };
        (func, w)
    };

    let (func_inner, w_inner) = build(true);
    assert!(
        check_anchored_with_all_facts(
            &[w_inner],
            &func_inner,
            &interns.types,
            Some(&interns),
            None,
            None,
            None
        )
        .is_err(),
        "escaped CellAlloc MUST NOT be assumed to preserve Vec len reached through an inner deref"
    );

    let (func_direct, w_direct) = build(false);
    assert!(
        check_anchored_with_all_facts(
            &[w_direct],
            &func_direct,
            &interns.types,
            Some(&interns),
            None,
            None,
            None
        )
        .is_ok(),
        "escaped CellAlloc preserves Vec len of a direct non-inner-deref entry parameter"
    );
}

#[test]
fn vec_reserve_and_shrink_fail_closed_with_custom_allocator() {
    use crate::analysis::field_effects::FieldEffects;

    const U32: TypeId = TypeId(50);
    const BOOL: TypeId = TypeId(51);
    const VEC_U32: TypeId = TypeId(52);
    const REF_VEC_U32: TypeId = TypeId(53);
    const MUT_REF_VEC_U32: TypeId = TypeId(54);
    const UNIT: TypeId = TypeId(55);

    let tbl = mk_vec_u32_test_table(U32, BOOL, VEC_U32, REF_VEC_U32, MUT_REF_VEC_U32, UNIT);

    for std_op in [
        StandardOperation::VecReserve,
        StandardOperation::NativeVecReserve,
        StandardOperation::VecShrinkToFit,
        StandardOperation::NativeVecShrinkTo,
    ] {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 930,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![MUT_REF_VEC_U32],
                result: U32,
            },
        );
        let e = FuncBuilder::ENTRY;
        let vref = b.param(MUT_REF_VEC_U32, OriginId(0));
        let c1 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            OriginId(0),
        );
        let c2 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            OriginId(0),
        );
        let len1 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Nop,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
                args: vec![vref],
                track_caller: CallerLocation::None,
            },
            U32,
            OriginId(0),
        );
        let cond = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: c2,
                r: len1,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );
        b.effect(
            e,
            OpKind::Assert {
                cond,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: len1,
                    index: c2,
                },
                track_caller: CallerLocation::None,
            },
            OriginId(0),
        );
        let call_args = if matches!(std_op, StandardOperation::VecShrinkToFit) {
            vec![vref]
        } else {
            vec![vref, c2]
        };
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Nop,
                semantic: CallSemantic::Standard(std_op),
                args: call_args,
                track_caller: CallerLocation::None,
            },
            OriginId(0),
        );
        let len2 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Nop,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
                args: vec![vref],
                track_caller: CallerLocation::None,
            },
            U32,
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(Some(len2)));
        let func = b.finish();
        func.verify(&tbl).expect("func verifies");
        let w = AnchoredWitness::BoundsRemoved {
            block: e,
            index: c1,
            length: len2,
            fact: BoundsFact::Dominating {
                guard: GuardSite { block: e, cond },
                offset_index: 1,
                offset_fact: 2,
                strict: true,
            },
        };

        // Absent FieldEffects fails closed.
        assert!(
            check_anchored_with_all_facts(
                std::slice::from_ref(&w),
                &func,
                &tbl,
                None,
                None,
                None,
                None,
            )
            .is_err(),
            "{std_op:?} must fail closed when field_effects is absent"
        );

        // Custom global allocator fails closed.
        let mut fe_custom = FieldEffects::default();
        fe_custom.has_custom_allocator = true;
        assert!(
            check_anchored_with_all_facts(
                std::slice::from_ref(&w),
                &func,
                &tbl,
                None,
                None,
                None,
                Some(&fe_custom),
            )
            .is_err(),
            "{std_op:?} must fail closed under a custom global allocator"
        );

        // Default global allocator allows length preservation.
        let mut fe_default = FieldEffects::default();
        fe_default.has_custom_allocator = false;
        assert!(
            check_anchored_with_all_facts(&[w], &func, &tbl, None, None, None, Some(&fe_default))
                .is_ok(),
            "{std_op:?} must preserve Vec length under default allocator"
        );
    }
}

#[test]
fn integer_min_lower_bound_and_unit_step_ne_loop_upper_bound() {
    const U32: TypeId = TypeId(60);
    const BOOL: TypeId = TypeId(61);

    let mut interns = Interns::new();
    let min_sym = interns.intern_str("integer_min");
    interns.types.insert(mk_int_desc(U32, false, 32));
    interns.types.insert(mk_bool_desc(BOOL));

    // 1. `m = integer_min(a, b); switch(m) { 1 => bb1, _ => bb2 }` proves `a >= 1` in `bb1`.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 940,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![U32, U32],
                result: U32,
            },
        );
        let e = FuncBuilder::ENTRY;
        let a = b.param(U32, OriginId(0));
        let b_arg = b.param(U32, OriginId(0));
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            OriginId(0),
        );
        let m = b.op(
            e,
            OpKind::Intrinsic {
                name: min_sym,
                types: vec![U32],
                fallback: None,
                args: vec![a, b_arg],
                track_caller: CallerLocation::None,
            },
            U32,
            OriginId(0),
        );
        let bb1 = b.block();
        let bb2 = b.block();
        b.terminate(
            e,
            RTerm::Switch {
                scrut: m,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(1, bb1)],
                default: BlockTarget::bare(bb2),
            },
        );
        b.terminate(bb1, RTerm::Return(Some(a)));
        b.terminate(bb2, RTerm::Return(Some(zero)));
        let func = b.finish();
        func.verify(&interns.types).expect("func verifies");
        let w = AnchoredWitness::BoundsRemoved {
            block: bb1,
            index: zero,
            length: a,
            fact: BoundsFact::Numeric(NumericBound::try_new(0, 1).unwrap()),
        };
        assert!(
            check_anchored_with_all_facts(
                &[w],
                &func,
                &interns.types,
                Some(&interns),
                None,
                None,
                None,
            )
            .is_ok(),
            "integer_min(a, b) == 1 must prove a >= 1"
        );
    }

    // 2. Unit-step loop `i = 0; while i != 2 { i = i + 1; }` proves `i <= 1` in loop body.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 941,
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
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            OriginId(0),
        );
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            OriginId(0),
        );
        let two = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            OriginId(0),
        );
        let hdr = b.block();
        let i = b.block_param(hdr, U32, OriginId(0));
        let body = b.block();
        let exit = b.block();
        b.terminate(e, RTerm::Goto(BlockTarget::new(hdr, vec![zero])));
        let eq = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: i,
                r: two,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: eq,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, body)],
                default: BlockTarget::bare(exit),
            },
        );
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::AddUnchecked,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            OriginId(0),
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![next])));
        b.terminate(exit, RTerm::Return(Some(i)));
        let func = b.finish();
        func.verify(&interns.types).expect("func verifies");
        let w = AnchoredWitness::BoundsRemoved {
            block: body,
            index: i,
            length: two,
            fact: BoundsFact::Numeric(NumericBound::try_new(1, 2).unwrap()),
        };
        assert!(
            check_anchored_with_all_facts(
                &[w],
                &func,
                &interns.types,
                Some(&interns),
                None,
                None,
                None,
            )
            .is_ok(),
            "unit-step loop i = 0; while i != 2 must prove i <= 1 in body"
        );
    }
}

#[test]
fn numeric_bounds_transfers_vec_len_lower_bound_across_push_without_transferring_upper_bound() {
    const U32: TypeId = TypeId(70);
    const BOOL: TypeId = TypeId(71);
    const UNIT: TypeId = TypeId(72);
    const SLICE_U32: TypeId = TypeId(73);
    const REF_SLICE_U32: TypeId = TypeId(74);
    const MUT_REF_SLICE_U32: TypeId = TypeId(75);
    const VEC_U32: TypeId = TypeId(76);
    const REF_VEC_U32: TypeId = TypeId(77);
    const MUT_REF_VEC_U32: TypeId = TypeId(78);

    let mut tbl = mk_vec_u32_test_table(U32, BOOL, VEC_U32, REF_VEC_U32, MUT_REF_VEC_U32, UNIT);
    tbl.insert(TypeDescriptor {
        id: SLICE_U32,
        name: None,
        kind: TypeKind::Slice(U32),
        layout: LayoutFacts::default(),
        js: mk_js_facts(SLICE_U32, None),
    });
    for (id, pointee, mutable) in [
        (REF_SLICE_U32, SLICE_U32, false),
        (MUT_REF_SLICE_U32, SLICE_U32, true),
    ] {
        tbl.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: mk_js_facts(id, None),
        });
    }

    // `assert(2 < len1); assert(len1 < 4); vec.push(0); len2 = (&mut vec).as_mut_slice().len();`
    // Since `len1 <= len2` (push only grows length), `len2 >= 3` holds, while `len2 <= 3` does NOT.
    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 3,
                local_hash: 951,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![MUT_REF_VEC_U32],
            result: U32,
        },
    );
    let e = FuncBuilder::ENTRY;
    let vmut = b.param(MUT_REF_VEC_U32, OriginId(0));
    let mk_c = |b: &mut FuncBuilder, bits: u128| {
        b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits,
                width: IntWidth::W32,
            }),
            U32,
            OriginId(0),
        )
    };
    let (c0, c1, c2, c4) = (
        mk_c(&mut b, 0),
        mk_c(&mut b, 1),
        mk_c(&mut b, 2),
        mk_c(&mut b, 4),
    );
    let vref = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(vmut),
            path: vec![Proj::Deref],
            mutable: false,
        },
        REF_VEC_U32,
        OriginId(0),
    );
    let s1 = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Nop,
            semantic: CallSemantic::Standard(StandardOperation::VecAsSlice),
            args: vec![vref],
            track_caller: CallerLocation::None,
        },
        REF_SLICE_U32,
        OriginId(0),
    );
    let len1 = b.op(
        e,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: s1,
            ty: REF_SLICE_U32,
        },
        U32,
        OriginId(0),
    );
    let lo_cond = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: c2,
            r: len1,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );
    b.effect(
        e,
        OpKind::Assert {
            cond: lo_cond,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: len1,
                index: c2,
            },
            track_caller: CallerLocation::None,
        },
        OriginId(0),
    );
    let hi_cond = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: len1,
            r: c4,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );
    b.effect(
        e,
        OpKind::Assert {
            cond: hi_cond,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: c4,
                index: len1,
            },
            track_caller: CallerLocation::None,
        },
        OriginId(0),
    );
    b.effect(
        e,
        OpKind::Call {
            callee: RCallee::Nop,
            semantic: CallSemantic::Standard(StandardOperation::VecPush),
            args: vec![vmut, c0],
            track_caller: CallerLocation::None,
        },
        OriginId(0),
    );
    let s2 = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Nop,
            semantic: CallSemantic::Standard(StandardOperation::VecAsMutSlice),
            args: vec![vmut],
            track_caller: CallerLocation::None,
        },
        MUT_REF_SLICE_U32,
        OriginId(0),
    );
    let len2 = b.op(
        e,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: s2,
            ty: MUT_REF_SLICE_U32,
        },
        U32,
        OriginId(0),
    );
    b.terminate(e, RTerm::Return(Some(len2)));
    let func = b.finish();
    func.verify(&tbl).expect("func verifies");

    let w_lo = AnchoredWitness::BoundsRemoved {
        block: e,
        index: c1,
        length: len2,
        fact: BoundsFact::Numeric(NumericBound::try_new(1, 3).unwrap()),
    };
    assert!(
        check_anchored_with_all_facts(&[w_lo], &func, &tbl, None, None, None, None).is_ok(),
        "lower bound len1 >= 3 must transfer across VecPush to len2 >= 3"
    );

    let w_hi = AnchoredWitness::BoundsRemoved {
        block: e,
        index: len2,
        length: c4,
        fact: BoundsFact::Numeric(NumericBound::try_new(3, 4).unwrap()),
    };
    assert!(
        check_anchored_with_all_facts(&[w_hi], &func, &tbl, None, None, None, None).is_err(),
        "upper bound len1 <= 3 MUST NOT transfer across VecPush to len2"
    );
}

#[test]
fn numeric_bound_verifies_wrapping_sub_reverse_transfer() {
    const U32: TypeId = TypeId(410);
    const BOOL: TypeId = TypeId(411);
    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(U32, false, 32));
    tbl.insert(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::unknown(true),
        js: JsFacts::plain(BOOL),
    });

    // Shape from `core::num::from_str_radix`:
    //   len != 0, len != 1, (len - 1) <= 1 => len == 2; idx < len => idx <= 1 < 2.
    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 4,
                local_hash: 410,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![U32, U32],
            result: U32,
        },
    );
    let e = FuncBuilder::ENTRY;
    let b_nz = b.block();
    let b_ge2 = b.block();
    let b_sub = b.block();
    let b_site = b.block();
    let b_exit = b.block();

    let len = b.param(U32, OriginId(0));
    let idx = b.param(U32, OriginId(0));
    let c0 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let c1 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    b.terminate(
        e,
        RTerm::Switch {
            scrut: len,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, b_exit)],
            default: BlockTarget::bare(b_nz),
        },
    );
    b.terminate(
        b_nz,
        RTerm::Switch {
            scrut: len,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(1, b_exit)],
            default: BlockTarget::bare(b_ge2),
        },
    );
    let sub1 = b.op(
        b_ge2,
        OpKind::Binary {
            op: BinaryOp::Sub,
            l: len,
            r: c1,
            ty: U32,
        },
        U32,
        OriginId(0),
    );
    let le1 = b.op(
        b_ge2,
        OpKind::Binary {
            op: BinaryOp::Le,
            l: sub1,
            r: c1,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );
    b.terminate(
        b_ge2,
        RTerm::Switch {
            scrut: le1,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, b_exit)],
            default: BlockTarget::bare(b_sub),
        },
    );
    let gt = b.op(
        b_sub,
        OpKind::Binary {
            op: BinaryOp::Gt,
            l: len,
            r: idx,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );
    b.terminate(
        b_sub,
        RTerm::Switch {
            scrut: gt,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, b_exit)],
            default: BlockTarget::bare(b_site),
        },
    );
    b.terminate(b_site, RTerm::Return(Some(idx)));
    b.terminate(b_exit, RTerm::Return(Some(c0)));
    let func = b.finish();
    func.verify(&tbl).expect("func verifies");

    let w_ok = AnchoredWitness::BoundsRemoved {
        block: b_site,
        index: idx,
        length: len,
        fact: BoundsFact::Numeric(NumericBound::try_new(1, 2).unwrap()),
    };
    assert!(
        check_anchored(&[w_ok], &func, &tbl).is_ok(),
        "(len - 1) <= 1 with len != 0, 1 implies len == 2 and idx <= 1"
    );

    // Negative control: at `b_sub` before `len > idx`, `idx` has no upper bound.
    let w_bad = AnchoredWitness::BoundsRemoved {
        block: b_sub,
        index: idx,
        length: len,
        fact: BoundsFact::Numeric(NumericBound::try_new(1, 2).unwrap()),
    };
    assert!(
        check_anchored(&[w_bad], &func, &tbl).is_err(),
        "idx is unbounded before len > idx guard"
    );
}
