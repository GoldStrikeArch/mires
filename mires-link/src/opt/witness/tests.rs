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

fn mk_synthetic_borrow_state_interns() -> Interns {
    use crate::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, HeapAllocator, NominalAbi, PinnedBoundary,
        StructCandidate, StructMeta,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::StrId;

    const U32: TypeId = TypeId(420);
    const BOOL: TypeId = TypeId(421);
    const VEC_U32: TypeId = TypeId(422);
    const MUT_REF_VEC_U32: TypeId = TypeId(423);
    const SLICE_U32: TypeId = TypeId(424);
    const MUT_REF_SLICE_U32: TypeId = TypeId(425);
    const STATE: TypeId = TypeId(426);
    const MUT_REF_STATE: TypeId = TypeId(427);
    const RAW_MUT_STATE: TypeId = TypeId(428);

    let mut interns = Interns::new();
    let len_field_name = interns.intern_str("len");
    let buf_field_name = interns.intern_str("buf");
    let tbl = &mut interns.types;
    tbl.insert(mk_int_desc(U32, false, 32));
    tbl.insert(mk_bool_desc(BOOL));
    let mut vec_fields = IndexVec::new();
    vec_fields.push(FieldDescriptor {
        key: FieldKey::Name(buf_field_name),
        ty: U32,
        offset: 0,
    });
    vec_fields.push(FieldDescriptor {
        key: FieldKey::Name(len_field_name),
        ty: U32,
        offset: 4,
    });
    tbl.insert(TypeDescriptor {
        id: VEC_U32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 4,
                local_hash: 420,
            },
            args: vec![U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: vec_fields,
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(VEC_U32),
    });
    tbl.insert(TypeDescriptor {
        id: MUT_REF_VEC_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: VEC_U32,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(MUT_REF_VEC_U32),
    });
    tbl.insert(TypeDescriptor {
        id: SLICE_U32,
        name: None,
        kind: TypeKind::Slice(U32),
        layout: LayoutFacts::unknown(false),
        js: JsFacts::plain(SLICE_U32),
    });
    tbl.insert(TypeDescriptor {
        id: MUT_REF_SLICE_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: SLICE_U32,
            mutable: true,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(MUT_REF_SLICE_U32),
    });
    let mut state_fields = IndexVec::new();
    state_fields.push(FieldDescriptor {
        key: FieldKey::Index(0),
        ty: VEC_U32,
        offset: 0,
    });
    state_fields.push(FieldDescriptor {
        key: FieldKey::Index(1),
        ty: U32,
        offset: 8,
    });
    tbl.insert(TypeDescriptor {
        id: STATE,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 4,
                local_hash: 421,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: state_fields,
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(STATE),
    });
    tbl.insert(TypeDescriptor {
        id: MUT_REF_STATE,
        name: None,
        kind: TypeKind::Reference {
            pointee: STATE,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(MUT_REF_STATE),
    });
    tbl.insert(TypeDescriptor {
        id: RAW_MUT_STATE,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: STATE,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(RAW_MUT_STATE),
    });
    interns
}

#[derive(Clone, Copy)]
enum SyntheticStoreCase {
    DisjointSyntheticField,
    ChainedSyntheticVecHeader,
    RawPtrSyntheticField,
}

fn run_synthetic_borrow_store_case(
    interns: &Interns,
    case: SyntheticStoreCase,
) -> Result<(), RecordedWitnessError> {
    const U32: TypeId = TypeId(420);
    const BOOL: TypeId = TypeId(421);
    const VEC_U32: TypeId = TypeId(422);
    const MUT_REF_VEC_U32: TypeId = TypeId(423);
    const MUT_REF_SLICE_U32: TypeId = TypeId(425);
    const MUT_REF_STATE: TypeId = TypeId(427);
    const RAW_MUT_STATE: TypeId = TypeId(428);

    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 4,
                local_hash: 422,
            },
            instantiation: case as u128,
        },
        Signature {
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
            arguments: vec![MUT_REF_STATE, U32, RAW_MUT_STATE],
            result: U32,
        },
    );
    let e = FuncBuilder::ENTRY;
    let state = b.param(MUT_REF_STATE, OriginId(0));
    let idx = b.param(U32, OriginId(0));
    let raw_state = b.param(RAW_MUT_STATE, OriginId(0));
    let c0 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let vec_ref1 = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(state),
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: VEC_U32,
                },
            ],
            mutable: true,
        },
        MUT_REF_VEC_U32,
        OriginId(0),
    );
    let slice1 = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Nop,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
            args: vec![vec_ref1],
            track_caller: CallerLocation::None,
        },
        MUT_REF_SLICE_U32,
        OriginId(0),
    );
    let len1 = b.op(
        e,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: slice1,
            ty: MUT_REF_SLICE_U32,
        },
        U32,
        OriginId(0),
    );
    let cond = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: idx,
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
                index: idx,
            },
            track_caller: CallerLocation::None,
        },
        OriginId(0),
    );
    match case {
        SyntheticStoreCase::DisjointSyntheticField => {
            // Synthetic `BorrowView` carrying the pointee type `U32` directly (not `&mut U32`).
            let sibling_ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(state),
                    path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                    mutable: true,
                },
                U32,
                OriginId(0),
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: sibling_ptr,
                    v: c0,
                },
                OriginId(0),
            );
        }
        SyntheticStoreCase::ChainedSyntheticVecHeader => {
            // Two-step synthetic `BorrowView` projecting into `state.vec.len`.
            let synth_vec = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(state),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: VEC_U32,
                        },
                    ],
                    mutable: true,
                },
                VEC_U32,
                OriginId(0),
            );
            let synth_len = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(synth_vec),
                    path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                    mutable: true,
                },
                U32,
                OriginId(0),
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: synth_len,
                    v: c0,
                },
                OriginId(0),
            );
        }
        SyntheticStoreCase::RawPtrSyntheticField => {
            // Synthetic `BorrowView` rooted in a raw pointer `*mut State`.
            let raw_field = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(raw_state),
                    path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                    mutable: true,
                },
                U32,
                OriginId(0),
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: raw_field,
                    v: c0,
                },
                OriginId(0),
            );
        }
    }
    let vec_ref2 = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(vec_ref1),
            path: vec![Proj::Deref],
            mutable: true,
        },
        MUT_REF_VEC_U32,
        OriginId(0),
    );
    let slice2 = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Nop,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
            args: vec![vec_ref2],
            track_caller: CallerLocation::None,
        },
        MUT_REF_SLICE_U32,
        OriginId(0),
    );
    let len2 = b.op(
        e,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: slice2,
            ty: MUT_REF_SLICE_U32,
        },
        U32,
        OriginId(0),
    );
    b.terminate(e, RTerm::Return(Some(len2)));
    let func = b.finish();
    func.verify(&interns.types).expect("func verifies");
    let w = AnchoredWitness::BoundsRemoved {
        block: e,
        index: idx,
        length: len2,
        fact: BoundsFact::Dominating {
            guard: GuardSite { block: e, cond },
            offset_index: 0,
            offset_fact: 0,
            strict: true,
        },
    };
    check_anchored_with_all_facts(&[w], &func, &interns.types, Some(interns), None, None, None)
}

#[test]
fn synthetic_borrow_view_disjoint_field_store_preserves_vec_len() {
    let interns = mk_synthetic_borrow_state_interns();
    assert!(
        run_synthetic_borrow_store_case(&interns, SyntheticStoreCase::DisjointSyntheticField)
            .is_ok(),
        "disjoint synthetic BorrowView field store must preserve Vec length"
    );
    assert!(
        run_synthetic_borrow_store_case(&interns, SyntheticStoreCase::ChainedSyntheticVecHeader)
            .is_err(),
        "chained synthetic BorrowView into Vec.len header MUST fail closed"
    );
    assert!(
        run_synthetic_borrow_store_case(&interns, SyntheticStoreCase::RawPtrSyntheticField)
            .is_err(),
        "synthetic BorrowView dereferencing a raw pointer MUST fail closed"
    );
}

fn mk_tree_vec_node_table() -> TypeTable {
    use crate::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, HeapAllocator, NominalAbi, PinnedBoundary,
        StructCandidate, StructMeta,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::StrId;

    const U32: TypeId = TypeId(430);
    const BOOL: TypeId = TypeId(431);
    const VEC_U32: TypeId = TypeId(432);
    const NODE: TypeId = TypeId(433);
    const VEC_NODE: TypeId = TypeId(434);
    const REF_VEC_NODE: TypeId = TypeId(435);
    const MUT_REF_VEC_NODE: TypeId = TypeId(436);
    const SLICE_NODE: TypeId = TypeId(437);
    const REF_SLICE_NODE: TypeId = TypeId(438);
    const MUT_REF_SLICE_NODE: TypeId = TypeId(439);
    const TREE: TypeId = TypeId(440);
    const MUT_REF_TREE: TypeId = TypeId(441);

    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(U32, false, 32));
    tbl.insert(mk_bool_desc(BOOL));
    tbl.insert(TypeDescriptor {
        id: VEC_U32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 4,
                local_hash: 430,
            },
            args: vec![U32],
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
        js: JsFacts::plain(VEC_U32),
    });
    let mut node_fields = IndexVec::new();
    node_fields.push(FieldDescriptor {
        key: FieldKey::Index(0),
        ty: U32,
        offset: 0,
    });
    node_fields.push(FieldDescriptor {
        key: FieldKey::Index(1),
        ty: VEC_U32,
        offset: 4,
    });
    tbl.insert(TypeDescriptor {
        id: NODE,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 4,
                local_hash: 431,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: node_fields,
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(NODE),
    });
    tbl.insert(TypeDescriptor {
        id: VEC_NODE,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 4,
                local_hash: 432,
            },
            args: vec![NODE],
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
        js: JsFacts::plain(VEC_NODE),
    });
    for (id, pointee, mutable, size) in [
        (REF_VEC_NODE, VEC_NODE, false, 4),
        (MUT_REF_VEC_NODE, VEC_NODE, true, 4),
        (REF_SLICE_NODE, SLICE_NODE, false, 8),
        (MUT_REF_SLICE_NODE, SLICE_NODE, true, 8),
        (MUT_REF_TREE, TREE, true, 4),
    ] {
        tbl.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(id),
        });
    }
    tbl.insert(TypeDescriptor {
        id: SLICE_NODE,
        name: None,
        kind: TypeKind::Slice(NODE),
        layout: LayoutFacts::unknown(false),
        js: JsFacts::plain(SLICE_NODE),
    });
    let mut tree_fields = IndexVec::new();
    tree_fields.push(FieldDescriptor {
        key: FieldKey::Index(0),
        ty: VEC_NODE,
        offset: 0,
    });
    tbl.insert(TypeDescriptor {
        id: TREE,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 4,
                local_hash: 433,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: tree_fields,
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(TREE),
    });
    tbl
}

#[test]
fn chained_synthetic_elem_ptr_store_of_vec_field_preserves_outer_vec_len() {
    const U32: TypeId = TypeId(430);
    const BOOL: TypeId = TypeId(431);
    const VEC_U32: TypeId = TypeId(432);
    const NODE: TypeId = TypeId(433);
    const VEC_NODE: TypeId = TypeId(434);
    const REF_VEC_NODE: TypeId = TypeId(435);
    const MUT_REF_VEC_NODE: TypeId = TypeId(436);
    const REF_SLICE_NODE: TypeId = TypeId(438);
    const MUT_REF_SLICE_NODE: TypeId = TypeId(439);
    const MUT_REF_TREE: TypeId = TypeId(441);

    let tbl = mk_tree_vec_node_table();

    let run_case = |overwrite_outer_vec: bool| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 4,
                    local_hash: 434,
                },
                instantiation: u128::from(overwrite_outer_vec),
            },
            Signature {
                abi: AbiSignature {
                    parameters: 4,
                    ..AbiSignature::default()
                },
                arguments: vec![MUT_REF_TREE, U32, VEC_U32, VEC_NODE],
                result: U32,
            },
        );
        let e = FuncBuilder::ENTRY;
        let tree = b.param(MUT_REF_TREE, OriginId(0));
        let idx = b.param(U32, OriginId(0));
        let new_children = b.param(VEC_U32, OriginId(0));
        let new_nodes = b.param(VEC_NODE, OriginId(0));

        let nodes_mut = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(tree),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: VEC_NODE,
                    },
                ],
                mutable: true,
            },
            MUT_REF_VEC_NODE,
            OriginId(0),
        );
        let slice1 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Nop,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
                args: vec![nodes_mut],
                track_caller: CallerLocation::None,
            },
            MUT_REF_SLICE_NODE,
            OriginId(0),
        );
        let len1 = b.op(
            e,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice1,
                ty: MUT_REF_SLICE_NODE,
            },
            U32,
            OriginId(0),
        );
        let cond = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: idx,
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
                    index: idx,
                },
                track_caller: CallerLocation::None,
            },
            OriginId(0),
        );
        if overwrite_outer_vec {
            let outer_synth = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(tree),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: VEC_NODE,
                        },
                    ],
                    mutable: true,
                },
                VEC_NODE,
                OriginId(0),
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: outer_synth,
                    v: new_nodes,
                },
                OriginId(0),
            );
        } else {
            // Two-step synthetic `BorrowView` into `tree.nodes[idx].children` (contains `Vec<u32>`).
            let elem = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(slice1),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: true,
                },
                NODE,
                OriginId(0),
            );
            let elem_children = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(elem),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: VEC_U32,
                        },
                    ],
                    mutable: true,
                },
                VEC_U32,
                OriginId(0),
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: elem_children,
                    v: new_children,
                },
                OriginId(0),
            );
        }
        let nodes_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(tree),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: VEC_NODE,
                    },
                ],
                mutable: false,
            },
            REF_VEC_NODE,
            OriginId(0),
        );
        let slice2 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Nop,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
                args: vec![nodes_ref],
                track_caller: CallerLocation::None,
            },
            REF_SLICE_NODE,
            OriginId(0),
        );
        let len2 = b.op(
            e,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice2,
                ty: REF_SLICE_NODE,
            },
            U32,
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(Some(len2)));
        let func = b.finish();
        func.verify(&tbl).expect("func verifies");
        let w = AnchoredWitness::BoundsRemoved {
            block: e,
            index: idx,
            length: len2,
            fact: BoundsFact::Dominating {
                guard: GuardSite { block: e, cond },
                offset_index: 0,
                offset_fact: 0,
                strict: true,
            },
        };
        check_anchored(&[w], &func, &tbl)
    };

    assert!(
        run_case(false).is_ok(),
        "writing Vec-containing field inside outer Vec element preserves outer Vec length"
    );
    assert!(
        run_case(true).is_err(),
        "overwriting outer Vec itself via synthetic BorrowView MUST fail closed"
    );
}

#[test]
fn downward_loop_sub_offset_2_verifies_via_non_underflowing_sub_reverse_transfer() {
    const U32: TypeId = TypeId(450);
    const BOOL: TypeId = TypeId(451);
    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(U32, false, 32));
    tbl.insert(mk_bool_desc(BOOL));

    // Positive shapes matching `rbush` reverse-path loops:
    //   1. `param <= len`, `!(param < 1)` => `param >= 1`, `prev = param - 1`, `prev > 0` => `param >= 2`,
    //      site index `prev - 1 = param - 2 < len`.
    //   2. `param <= len`, `!(0 == param)` => `param >= 1`, `prev = ((param - 1) - 0) + 0`, `prev > 0`
    //      => `param >= 2`, site index `prev - 1 = param - 2 < len`.
    for with_zero_offsets in [false, true] {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 4,
                    local_hash: 450,
                },
                instantiation: u128::from(with_zero_offsets),
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![U32],
                result: U32,
            },
        );
        let e = FuncBuilder::ENTRY;
        let hdr = b.block();
        let b_ge1 = b.block();
        let b_site = b.block();
        let b_back = b.block();
        let b_exit = b.block();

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
        let c1 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            OriginId(0),
        );
        b.terminate(e, RTerm::Goto(BlockTarget::new(hdr, vec![len])));

        let param = b.block_param(hdr, U32, OriginId(0));
        let guard_cond = if with_zero_offsets {
            b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: c0,
                    r: param,
                    ty: U32,
                },
                BOOL,
                OriginId(0),
            )
        } else {
            b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: param,
                    r: c1,
                    ty: U32,
                },
                BOOL,
                OriginId(0),
            )
        };
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: guard_cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, b_ge1)],
                default: BlockTarget::bare(b_exit),
            },
        );

        let dec = b.op(
            b_ge1,
            OpKind::Binary {
                op: BinaryOp::SubUnchecked,
                l: param,
                r: c1,
                ty: U32,
            },
            U32,
            OriginId(0),
        );
        let prev = if with_zero_offsets {
            let s0 = b.op(
                b_ge1,
                OpKind::Binary {
                    op: BinaryOp::SubUnchecked,
                    l: dec,
                    r: c0,
                    ty: U32,
                },
                U32,
                OriginId(0),
            );
            b.op(
                b_ge1,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: s0,
                    r: c0,
                    ty: U32,
                },
                U32,
                OriginId(0),
            )
        } else {
            dec
        };
        let bad_idx_early = b.op(
            b_ge1,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: prev,
                r: c1,
                ty: U32,
            },
            U32,
            OriginId(0),
        );
        let prev_gt0 = b.op(
            b_ge1,
            OpKind::Binary {
                op: BinaryOp::Gt,
                l: prev,
                r: c0,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );
        b.terminate(
            b_ge1,
            RTerm::Switch {
                scrut: prev_gt0,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, b_back)],
                default: BlockTarget::bare(b_site),
            },
        );

        let site_idx = b.op(
            b_site,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: prev,
                r: c1,
                ty: U32,
            },
            U32,
            OriginId(0),
        );
        b.terminate(b_site, RTerm::Goto(BlockTarget::bare(b_back)));
        b.terminate(b_back, RTerm::Goto(BlockTarget::new(hdr, vec![dec])));
        b.terminate(b_exit, RTerm::Return(Some(c0)));
        let func = b.finish();
        func.verify(&tbl).expect("func verifies");

        let w_ok = AnchoredWitness::BoundsRemoved {
            block: b_site,
            index: site_idx,
            length: len,
            fact: BoundsFact::DownwardLoop {
                header: hdr,
                param,
                guard: GuardSite {
                    block: b_ge1,
                    cond: guard_cond,
                },
                sub_offset: 2,
                strict: false,
            },
        };
        assert!(
            check_anchored(&[w_ok], &func, &tbl).is_ok(),
            "param >= 1 and (param - 1) > 0 must certify param >= 2 for sub_offset=2 (zero_offsets={with_zero_offsets})"
        );

        // Negative control 1: at `b_ge1` before `prev > 0`, `param` may equal 1 so `param - 2` wraps!
        let w_early = AnchoredWitness::BoundsRemoved {
            block: b_ge1,
            index: bad_idx_early,
            length: len,
            fact: BoundsFact::DownwardLoop {
                header: hdr,
                param,
                guard: GuardSite {
                    block: b_ge1,
                    cond: guard_cond,
                },
                sub_offset: 2,
                strict: false,
            },
        };
        assert!(
            check_anchored(&[w_early], &func, &tbl).is_err(),
            "sub_offset=2 MUST fail closed when only param >= 1 is proven"
        );
    }
}

#[test]
fn wrapping_sub_lower_bound_without_no_underflow_guard_fails_closed() {
    const U32: TypeId = TypeId(450);
    const BOOL: TypeId = TypeId(451);
    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(U32, false, 32));
    tbl.insert(mk_bool_desc(BOOL));

    // `(p - 1) > 0` WITHOUT an independent `p >= 1` guard MUST NOT infer `p >= 2`, because
    // `p == 0` wraps `(0 - 1) == u32::MAX > 0`!
    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 4,
                local_hash: 451,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![U32],
            result: U32,
        },
    );
    let e = FuncBuilder::ENTRY;
    let b_gt = b.block();
    let b_exit = b.block();
    let p = b.param(U32, OriginId(0));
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
    let sub1 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Sub,
            l: p,
            r: c1,
            ty: U32,
        },
        U32,
        OriginId(0),
    );
    let gt0 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Gt,
            l: sub1,
            r: c0,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );
    b.terminate(
        e,
        RTerm::Switch {
            scrut: gt0,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, b_exit)],
            default: BlockTarget::bare(b_gt),
        },
    );
    b.terminate(b_gt, RTerm::Return(Some(p)));
    b.terminate(b_exit, RTerm::Return(Some(c0)));
    let func = b.finish();
    func.verify(&tbl).expect("func verifies");

    // Claiming `1 < p` (`p >= 2`) is UNSOUND at `b_gt` because `p == 0` satisfies `(0 - 1) > 0`.
    let w_wrap = AnchoredWitness::BoundsRemoved {
        block: b_gt,
        index: c1,
        length: p,
        fact: BoundsFact::Numeric(NumericBound::try_new(1, 2).unwrap()),
    };
    assert!(
        check_anchored(&[w_wrap], &func, &tbl).is_err(),
        "(p - 1) > 0 without independent p >= 1 MUST NOT infer p >= 2 (wrapping underflow at p == 0)"
    );
}

#[test]
fn bounds_memo_handles_deep_comparison_diamond_without_blowup_or_cycle_poisoning() {
    const U32: TypeId = TypeId(460);
    const BOOL: TypeId = TypeId(461);
    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(U32, false, 32));
    tbl.insert(mk_bool_desc(BOOL));

    // Build a 16-variable mutually-constrained diamond (`x[i] <= x[i+1]` AND `x[i] <= x[i+2]`
    // plus symmetric back-edges `x[i+1] <= x[i]` for `i == 0` to induce a DFS cycle `x0 <-> x1`),
    // anchored by `x[15] < 100`, plus an unconstrained cyclic pair `(u, v)` with `u <= v && v <= u`.
    const N: usize = 16;
    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 4,
                local_hash: 460,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: (N + 2) as u16,
                ..AbiSignature::default()
            },
            arguments: vec![U32; N + 2],
            result: U32,
        },
    );
    let e = FuncBuilder::ENTRY;
    let xs: Vec<ValueId> = (0..N).map(|_| b.param(U32, OriginId(0))).collect();
    let u = b.param(U32, OriginId(0));
    let v = b.param(U32, OriginId(0));
    let c10 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 10,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let c100 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 100,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let assert_cmp = |b: &mut FuncBuilder, op: BinaryOp, l: ValueId, r: ValueId| {
        let c = b.op(e, OpKind::Binary { op, l, r, ty: U32 }, BOOL, OriginId(0));
        b.effect(
            e,
            OpKind::Assert {
                cond: c,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: r,
                    index: l,
                },
                track_caller: CallerLocation::None,
            },
            OriginId(0),
        );
    };

    // Cyclic pair `(x[0], x[1])` where `x[0] <= x[1]`, `x[1] <= x[0]`, and `x[1] < 10`:
    // querying `x[0]` cuts a cycle back to `x[0]` inside `x[1]`; `x[1]`'s cycle-tainted result
    // must be evicted when `x[0]` finishes so a later query on `x[1]` still sees `x[1] <= 9`.
    assert_cmp(&mut b, BinaryOp::Le, xs[0], xs[1]);
    assert_cmp(&mut b, BinaryOp::Le, xs[1], xs[0]);
    assert_cmp(&mut b, BinaryOp::Lt, xs[1], c10);

    // Deep diamond DAG `xs[i] <= xs[i+1]` and `xs[i] <= xs[i+2]` (exponential without memo!).
    for i in 0..(N - 1) {
        assert_cmp(&mut b, BinaryOp::Le, xs[i], xs[i + 1]);
        if i + 2 < N {
            assert_cmp(&mut b, BinaryOp::Le, xs[i], xs[i + 2]);
        }
        assert_cmp(&mut b, BinaryOp::Le, xs[i + 1], xs[i]);
    }
    assert_cmp(&mut b, BinaryOp::Lt, xs[N - 1], c100);

    // Unconstrained mutual cycle: `u <= v` and `v <= u` with NO upper bound.
    assert_cmp(&mut b, BinaryOp::Le, u, v);
    assert_cmp(&mut b, BinaryOp::Le, v, u);

    b.terminate(e, RTerm::Return(Some(xs[0])));
    let func = b.finish();
    func.verify(&tbl).expect("func verifies");

    // Batch queries in one `WitnessCheckCx`: querying `xs[0]` first, then `xs[1]` and `xs[N-3]`.
    let good = [
        AnchoredWitness::BoundsRemoved {
            block: e,
            index: xs[0],
            length: c10,
            fact: BoundsFact::Numeric(NumericBound::try_new(9, 10).unwrap()),
        },
        AnchoredWitness::BoundsRemoved {
            block: e,
            index: xs[1],
            length: c10,
            fact: BoundsFact::Numeric(NumericBound::try_new(9, 10).unwrap()),
        },
        AnchoredWitness::BoundsRemoved {
            block: e,
            index: xs[N - 3],
            length: c100,
            fact: BoundsFact::Numeric(NumericBound::try_new(99, 100).unwrap()),
        },
    ];
    assert!(
        check_anchored(&good, &func, &tbl).is_ok(),
        "memoized cyclic diamond must verify rapidly without cycle-poisoning xs[1]"
    );

    // Negative control: unconstrained cycle `u <= v && v <= u` MUST NOT prove `u < 100`.
    let bad = [AnchoredWitness::BoundsRemoved {
        block: e,
        index: u,
        length: c100,
        fact: BoundsFact::Numeric(NumericBound::try_new(99, 100).unwrap()),
    }];
    assert!(
        check_anchored(&bad, &func, &tbl).is_err(),
        "unconstrained cyclic inequalities u <= v && v <= u MUST fail closed"
    );
}

#[derive(Clone, Copy)]
struct VecSliceTys {
    u32_ty: TypeId,
    bool_ty: TypeId,
    vec_ty: TypeId,
    ref_vec: TypeId,
    mut_ref_vec: TypeId,
    unit_ty: TypeId,
    slice_u32: TypeId,
    ref_slice: TypeId,
    mut_ref_slice: TypeId,
    ref_u32: TypeId,
    mut_ref_u32: TypeId,
}

fn mk_vec_slice_u32_test_table(t: VecSliceTys) -> TypeTable {
    use crate::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, HeapAllocator, NominalAbi, PinnedBoundary,
        StructCandidate, StructMeta,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::StrId;

    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(t.u32_ty, false, 32));
    tbl.insert(mk_bool_desc(t.bool_ty));
    tbl.insert(TypeDescriptor {
        id: t.unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::MIN),
        js: mk_js_facts(t.unit_ty, None),
    });
    let mut vec_fields = IndexVec::new();
    vec_fields.push(FieldDescriptor {
        key: FieldKey::Index(0),
        ty: t.u32_ty,
        offset: 0,
    });
    vec_fields.push(FieldDescriptor {
        key: FieldKey::Index(1),
        ty: t.u32_ty,
        offset: 4,
    });
    tbl.insert(TypeDescriptor {
        id: t.vec_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 342,
            },
            args: vec![t.u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: vec_fields,
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t.vec_ty)
        },
    });
    tbl.insert(TypeDescriptor {
        id: t.slice_u32,
        name: None,
        kind: TypeKind::Slice(t.u32_ty),
        layout: LayoutFacts::default(),
        js: mk_js_facts(t.slice_u32, None),
    });
    for (id, pointee, mutable, size) in [
        (t.ref_vec, t.vec_ty, false, 4),
        (t.mut_ref_vec, t.vec_ty, true, 4),
        (t.ref_slice, t.slice_u32, false, 8),
        (t.mut_ref_slice, t.slice_u32, true, 8),
        (t.ref_u32, t.u32_ty, false, 4),
        (t.mut_ref_u32, t.u32_ty, true, 4),
    ] {
        tbl.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(4).unwrap()),
            js: mk_js_facts(id, None),
        });
    }
    tbl
}

#[test]
fn vec_field_of_deref_matches_native_vec_as_slice_len() {
    use mires_object::jir::interns::StrId;

    const U32: TypeId = TypeId(470);
    const BOOL: TypeId = TypeId(471);
    const VEC_U32: TypeId = TypeId(472);
    const REF_VEC: TypeId = TypeId(473);
    const MUT_REF_VEC: TypeId = TypeId(474);
    const UNIT: TypeId = TypeId(475);
    const SLICE_U32: TypeId = TypeId(476);
    const REF_SLICE: TypeId = TypeId(477);
    const MUT_REF_SLICE: TypeId = TypeId(478);
    const REF_U32: TypeId = TypeId(479);
    const MUT_REF_U32: TypeId = TypeId(480);

    let tbl = mk_vec_slice_u32_test_table(VecSliceTys {
        u32_ty: U32,
        bool_ty: BOOL,
        vec_ty: VEC_U32,
        ref_vec: REF_VEC,
        mut_ref_vec: MUT_REF_VEC,
        unit_ty: UNIT,
        slice_u32: SLICE_U32,
        ref_slice: REF_SLICE,
        mut_ref_slice: MUT_REF_SLICE,
        ref_u32: REF_U32,
        mut_ref_u32: MUT_REF_U32,
    });

    // `Field(Deref(BorrowView(Value(v), [])), 1)` vs
    // `PtrMetadata(NativeVecAsSlice(BorrowView(Value(v), [])))` with an intervening ordinary call.
    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 4,
                local_hash: 470,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![U32],
            result: U32,
        },
    );
    let e = FuncBuilder::ENTRY;
    let idx = b.param(U32, OriginId(0));
    let v = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Nop,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            args: vec![],
            track_caller: CallerLocation::None,
        },
        VEC_U32,
        OriginId(0),
    );
    let ref1 = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(v),
            path: vec![],
            mutable: false,
        },
        REF_VEC,
        OriginId(0),
    );
    let deref_v = b.op(e, OpKind::Deref(ref1), VEC_U32, OriginId(0));
    let len1 = b.op(
        e,
        OpKind::Field {
            base: deref_v,
            variant: None,
            field: 1,
        },
        U32,
        OriginId(0),
    );
    let guard = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: idx,
            r: len1,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );
    b.effect(
        e,
        OpKind::Assert {
            cond: guard,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: len1,
                index: idx,
            },
            track_caller: CallerLocation::None,
        },
        OriginId(0),
    );
    let _opaque = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 4,
                        local_hash: 999,
                    },
                    instantiation: 0,
                },
                link_name: StrId(0),
            },
            semantic: CallSemantic::Ordinary,
            args: vec![],
            track_caller: CallerLocation::None,
        },
        U32,
        OriginId(0),
    );
    let ref2 = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(v),
            path: vec![],
            mutable: false,
        },
        REF_VEC,
        OriginId(0),
    );
    let sl = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Nop,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            args: vec![ref2],
            track_caller: CallerLocation::None,
        },
        REF_SLICE,
        OriginId(0),
    );
    let len2 = b.op(
        e,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: sl,
            ty: REF_SLICE,
        },
        U32,
        OriginId(0),
    );
    b.terminate(e, RTerm::Return(Some(len2)));
    let func = b.finish();
    func.verify(&tbl).expect("case 1 verifies");

    let w = [AnchoredWitness::BoundsRemoved {
        block: e,
        index: idx,
        length: len2,
        fact: BoundsFact::Dominating {
            guard: GuardSite {
                block: e,
                cond: guard,
            },
            offset_index: 0,
            offset_fact: 0,
            strict: true,
        },
    }];
    assert!(
        check_anchored(&w, &func, &tbl).is_ok(),
        "Field(Deref(&v), len) must match PtrMetadata(NativeVecAsSlice(&v)) on local immutable Vec"
    );
}

#[derive(Clone, Copy)]
enum MonotoneLocalVecMode {
    MonotonePushOnly,
    WithPop,
    EscapesVecByVal,
}

fn build_monotone_local_vec_fixture(
    t: &VecSliceTys,
    mode: MonotoneLocalVecMode,
) -> (Func, AnchoredWitness) {
    use mires_object::jir::interns::StrId;

    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 4,
                local_hash: 471,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![t.u32_ty],
            result: t.u32_ty,
        },
    );
    let e = FuncBuilder::ENTRY;
    let idx = b.param(t.u32_ty, OriginId(0));
    let cell = b.cell(t.u32_ty, false, OriginId(0));
    let c0 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        t.u32_ty,
        OriginId(0),
    );
    let std_call = |b: &mut FuncBuilder, op, args, ty| {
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
    let v = std_call(
        &mut b,
        StandardOperation::NativeVecWithCapacity,
        vec![c0],
        t.vec_ty,
    );
    let push_ref = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(v),
            path: vec![],
            mutable: true,
        },
        t.mut_ref_vec,
        OriginId(0),
    );
    b.effect(
        e,
        OpKind::Call {
            callee: RCallee::Nop,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            args: vec![push_ref, idx],
            track_caller: CallerLocation::None,
        },
        OriginId(0),
    );
    let mref = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(v),
            path: vec![],
            mutable: true,
        },
        t.mut_ref_vec,
        OriginId(0),
    );
    let sl1 = std_call(
        &mut b,
        StandardOperation::NativeVecAsMutSlice,
        vec![mref],
        t.mut_ref_slice,
    );
    let len1 = b.op(
        e,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: sl1,
            ty: t.mut_ref_slice,
        },
        t.u32_ty,
        OriginId(0),
    );
    let guard = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: idx,
            r: len1,
            ty: t.u32_ty,
        },
        t.bool_ty,
        OriginId(0),
    );
    b.effect(
        e,
        OpKind::Assert {
            cond: guard,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: len1,
                index: idx,
            },
            track_caller: CallerLocation::None,
        },
        OriginId(0),
    );
    b.effect(e, OpKind::CellAlloc(cell), OriginId(0));
    let _cell_ref = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Cell(cell),
            path: vec![],
            mutable: false,
        },
        t.ref_u32,
        OriginId(0),
    );
    let mk_direct = |hash, args| OpKind::Call {
        callee: RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 4,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            link_name: StrId(0),
        },
        semantic: CallSemantic::Ordinary,
        args,
        track_caller: CallerLocation::None,
    };
    match mode {
        MonotoneLocalVecMode::MonotonePushOnly => {
            let _call = b.op(e, mk_direct(998, vec![]), t.u32_ty, OriginId(0));
        }
        MonotoneLocalVecMode::WithPop => {
            let pop_ref = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path: vec![],
                    mutable: true,
                },
                t.mut_ref_vec,
                OriginId(0),
            );
            let _pop = std_call(
                &mut b,
                StandardOperation::NativeVecPop,
                vec![pop_ref],
                t.u32_ty,
            );
        }
        MonotoneLocalVecMode::EscapesVecByVal => {
            let _esc = b.op(e, mk_direct(997, vec![v]), t.u32_ty, OriginId(0));
        }
    }
    let iref = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(v),
            path: vec![],
            mutable: false,
        },
        t.ref_vec,
        OriginId(0),
    );
    let sl2 = std_call(
        &mut b,
        StandardOperation::NativeVecAsSlice,
        vec![iref],
        t.ref_slice,
    );
    let len2 = b.op(
        e,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: sl2,
            ty: t.ref_slice,
        },
        t.u32_ty,
        OriginId(0),
    );
    b.terminate(e, RTerm::Return(Some(len2)));
    let w = AnchoredWitness::BoundsRemoved {
        block: e,
        index: idx,
        length: len2,
        fact: BoundsFact::Dominating {
            guard: GuardSite {
                block: e,
                cond: guard,
            },
            offset_index: 0,
            offset_fact: 0,
            strict: true,
        },
    };
    (b.finish(), w)
}

#[test]
fn monotone_local_vec_preserves_len_across_cell_alloc_and_call_and_rejects_pop_or_escape() {
    let tys = VecSliceTys {
        u32_ty: TypeId(470),
        bool_ty: TypeId(471),
        vec_ty: TypeId(472),
        ref_vec: TypeId(473),
        mut_ref_vec: TypeId(474),
        unit_ty: TypeId(475),
        slice_u32: TypeId(476),
        ref_slice: TypeId(477),
        mut_ref_slice: TypeId(478),
        ref_u32: TypeId(479),
        mut_ref_u32: TypeId(480),
    };
    let tbl = mk_vec_slice_u32_test_table(VecSliceTys { ..tys });

    for mode in [
        MonotoneLocalVecMode::MonotonePushOnly,
        MonotoneLocalVecMode::WithPop,
        MonotoneLocalVecMode::EscapesVecByVal,
    ] {
        let (func, w) = build_monotone_local_vec_fixture(&tys, mode);
        func.verify(&tbl).expect("monotone func verifies");
        match mode {
            MonotoneLocalVecMode::MonotonePushOnly => assert!(
                check_anchored(&[w], &func, &tbl).is_ok(),
                "monotone push-only local Vec must preserve len1 <= len2 across CellAlloc and ordinary call"
            ),
            MonotoneLocalVecMode::WithPop => assert!(
                check_anchored(&[w], &func, &tbl).is_err(),
                "VecPop on local Vec MUST fail closed"
            ),
            MonotoneLocalVecMode::EscapesVecByVal => assert!(
                check_anchored(&[w], &func, &tbl).is_err(),
                "local Vec escaping by value to an ordinary call MUST fail closed"
            ),
        }
    }
}

#[derive(Clone, Copy)]
enum CoinductiveLocalVecCase {
    MutualValid,
    SelfIncrement,
    MutualIncrement,
}

fn build_coinductive_local_vec_fixture(
    t: &VecSliceTys,
    case: CoinductiveLocalVecCase,
) -> (Func, AnchoredWitness, AnchoredWitness) {
    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 4,
                local_hash: 480,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![t.ref_slice],
            result: t.u32_ty,
        },
    );
    let e = FuncBuilder::ENTRY;
    let b_nz = b.block();
    let b_exit = b.block();
    let input_sl = b.param(t.ref_slice, OriginId(0));
    let n = b.op(
        e,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: input_sl,
            ty: t.ref_slice,
        },
        t.u32_ty,
        OriginId(0),
    );
    let mk_c = |b: &mut FuncBuilder, bits| {
        b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits,
                width: IntWidth::W32,
            }),
            t.u32_ty,
            OriginId(0),
        )
    };
    let c0 = mk_c(&mut b, 0);
    let c1 = mk_c(&mut b, 1);
    let c6 = mk_c(&mut b, 6);
    let n_ge6 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Ge,
            l: n,
            r: c6,
            ty: t.u32_ty,
        },
        t.bool_ty,
        OriginId(0),
    );
    b.effect(
        e,
        OpKind::Assert {
            cond: n_ge6,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: n,
                index: c6,
            },
            track_caller: CallerLocation::None,
        },
        OriginId(0),
    );
    let mk_zero_vec = |b: &mut FuncBuilder| {
        let vec_v = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Nop,
                semantic: CallSemantic::Standard(StandardOperation::VecFromElem),
                args: vec![c0, n],
                track_caller: CallerLocation::None,
            },
            t.vec_ty,
            OriginId(0),
        );
        let vref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(vec_v),
                path: vec![],
                mutable: true,
            },
            t.mut_ref_vec,
            OriginId(0),
        );
        let sl = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Nop,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
                args: vec![vref],
                track_caller: CallerLocation::None,
            },
            t.mut_ref_slice,
            OriginId(0),
        );
        (vec_v, sl)
    };
    let (he, he_sl) = mk_zero_vec(&mut b);
    let (stack, stack_sl) = mk_zero_vec(&mut b);
    let load0 = |b: &mut FuncBuilder, blk, sl| {
        let p = b.op(
            blk,
            OpKind::BorrowView {
                root: Root::Value(sl),
                path: vec![Proj::Deref, Proj::Index(c0)],
                mutable: false,
            },
            t.ref_u32,
            OriginId(0),
        );
        b.op(blk, OpKind::Deref(p), t.u32_ty, OriginId(0))
    };
    let store0 = |b: &mut FuncBuilder, blk, sl, val| {
        let p = b.op(
            blk,
            OpKind::BorrowView {
                root: Root::Value(sl),
                path: vec![Proj::Deref, Proj::Index(c0)],
                mutable: true,
            },
            t.mut_ref_u32,
            OriginId(0),
        );
        b.effect(blk, OpKind::StoreThrough { ptr: p, v: val }, OriginId(0));
    };

    let a = load0(&mut b, e, stack_sl);
    let a_p1 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: a,
            r: c1,
            ty: t.u32_ty,
        },
        t.u32_ty,
        OriginId(0),
    );
    store0(&mut b, e, he_sl, a_p1);
    let b_enc = load0(&mut b, e, he_sl);
    b.terminate(
        e,
        RTerm::Switch {
            scrut: b_enc,
            scrut_ty: t.u32_ty,
            cases: vec![SwitchCase::bare(0, b_exit)],
            default: BlockTarget::bare(b_nz),
        },
    );
    let b_dec = b.op(
        b_nz,
        OpKind::Binary {
            op: BinaryOp::Sub,
            l: b_enc,
            r: c1,
            ty: t.u32_ty,
        },
        t.u32_ty,
        OriginId(0),
    );
    match case {
        CoinductiveLocalVecCase::MutualValid => {
            store0(&mut b, b_nz, stack_sl, b_dec);
            let b_p1 = b.op(
                b_nz,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: b_dec,
                    r: c1,
                    ty: t.u32_ty,
                },
                t.u32_ty,
                OriginId(0),
            );
            store0(&mut b, b_nz, he_sl, b_p1);
        }
        CoinductiveLocalVecCase::SelfIncrement => store0(&mut b, b_nz, stack_sl, a_p1),
        CoinductiveLocalVecCase::MutualIncrement => store0(&mut b, b_nz, stack_sl, b_enc),
    }
    b.terminate(b_nz, RTerm::Return(Some(a)));
    b.terminate(b_exit, RTerm::Return(Some(c0)));
    let w_stack = AnchoredWitness::BoundsRemoved {
        block: b_nz,
        index: a,
        length: n,
        fact: BoundsFact::LocalBoundedVec {
            vec_root: LocalVecRoot::Value(stack),
            load_val: a,
            sub_offset: SubOffset::Zero,
        },
    };
    let w_he = AnchoredWitness::BoundsRemoved {
        block: b_nz,
        index: b_dec,
        length: n,
        fact: BoundsFact::LocalBoundedVec {
            vec_root: LocalVecRoot::Value(he),
            load_val: b_enc,
            sub_offset: SubOffset::Guarded {
                offset: NonZeroU128::new(1).unwrap(),
                guard: GuardSite {
                    block: b_nz,
                    cond: b_enc,
                },
            },
        },
    };
    (b.finish(), w_stack, w_he)
}

#[test]
fn local_bounded_vec_coinductive_greatest_fixpoint_accepts_mutual_cycle_and_rejects_self_increment()
{
    let tys = VecSliceTys {
        u32_ty: TypeId(480),
        bool_ty: TypeId(481),
        vec_ty: TypeId(482),
        ref_vec: TypeId(483),
        mut_ref_vec: TypeId(484),
        unit_ty: TypeId(485),
        slice_u32: TypeId(486),
        ref_slice: TypeId(487),
        mut_ref_slice: TypeId(488),
        ref_u32: TypeId(489),
        mut_ref_u32: TypeId(490),
    };
    let tbl = mk_vec_slice_u32_test_table(VecSliceTys { ..tys });

    for case in [
        CoinductiveLocalVecCase::MutualValid,
        CoinductiveLocalVecCase::SelfIncrement,
        CoinductiveLocalVecCase::MutualIncrement,
    ] {
        let (func, w_stack, w_he) = build_coinductive_local_vec_fixture(&tys, case);
        func.verify(&tbl).expect("func verifies");
        match case {
            CoinductiveLocalVecCase::MutualValid => {
                assert!(
                    check_anchored(&[w_stack], &func, &tbl).is_ok(),
                    "co-inductive mutual local vecs (stack < n, he <= n) must certify stack"
                );
                assert!(
                    check_anchored(&[w_he], &func, &tbl).is_ok(),
                    "co-inductive mutual local vecs (stack < n, he <= n) must certify he - 1"
                );
            }
            CoinductiveLocalVecCase::SelfIncrement => {
                assert!(
                    check_anchored(&[w_stack], &func, &tbl).is_err(),
                    "self-incrementing local vec (stack[0] = stack[0] + 1) MUST fail closed"
                );
            }
            CoinductiveLocalVecCase::MutualIncrement => {
                assert!(
                    check_anchored(&[w_stack], &func, &tbl).is_err(),
                    "mutually incrementing local vecs without decrement MUST fail closed"
                );
                assert!(
                    check_anchored(&[w_he], &func, &tbl).is_err(),
                    "mutually incrementing he without decrement MUST fail closed"
                );
            }
        }
    }
}

#[test]
fn bounds_from_switch_edge_rejects_empty_cases_and_uses_query_block_for_transitive_guards() {
    const U32: TypeId = TypeId(491);
    const BOOL: TypeId = TypeId(492);
    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(U32, false, 32));
    tbl.insert(mk_bool_desc(BOOL));

    let item = ItemId {
        definition: DefinitionId {
            crate_id: 3,
            local_hash: 491,
        },
        instantiation: 0,
    };

    // 1. Transitive dominating guard: B0->B1 establishes `x <= y`, B1->B2 establishes `y < 27`,
    //    so at B2 `x < 27` holds (previously missed because `observe_cmp` queried `y` at B1).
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
    let b0 = FuncBuilder::ENTRY;
    let b1 = b.block();
    let b2 = b.block();
    let b_exit = b.block();
    let x = b.param(U32, OriginId(0));
    let y = b.param(U32, OriginId(0));
    let c27 = b.op(
        b0,
        OpKind::Const(ConstTree::Scalar {
            bits: 27,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let le = b.op(
        b0,
        OpKind::Binary {
            op: BinaryOp::Le,
            l: x,
            r: y,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );
    b.terminate(
        b0,
        RTerm::Switch {
            scrut: le,
            scrut_ty: BOOL,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget {
                    block: b_exit,
                    args: vec![],
                },
            }],
            default: BlockTarget {
                block: b1,
                args: vec![],
            },
        },
    );
    let lt = b.op(
        b1,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: y,
            r: c27,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );
    b.terminate(
        b1,
        RTerm::Switch {
            scrut: lt,
            scrut_ty: BOOL,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget {
                    block: b_exit,
                    args: vec![],
                },
            }],
            default: BlockTarget {
                block: b2,
                args: vec![],
            },
        },
    );
    b.terminate(b2, RTerm::Return(Some(x)));
    b.terminate(b_exit, RTerm::Return(Some(y)));
    let f = b.finish();
    f.verify(&tbl).expect("transitive guard func verifies");
    let w = [AnchoredWitness::BoundsRemoved {
        block: b2,
        index: x,
        length: c27,
        fact: BoundsFact::Numeric(NumericBound {
            index_hi: 26,
            length_lo: 27,
        }),
    }];
    assert!(
        check_anchored(&w, &f, &tbl).is_ok(),
        "transitive B0->B1 (x <= y) + B1->B2 (y < 27) must certify x <= 26 at B2"
    );

    // 2. Empty `cases: []` Switch must NEVER treat `default` as proving `scrut == true` (S1).
    let mut b_empty = FuncBuilder::new(
        item,
        Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![U32],
            result: U32,
        },
    );
    let e0 = FuncBuilder::ENTRY;
    let e1 = b_empty.block();
    let e_merge = b_empty.block();
    let ex = b_empty.param(U32, OriginId(0));
    let ec0 = b_empty.op(
        e0,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let ec10 = b_empty.op(
        e0,
        OpKind::Const(ConstTree::Scalar {
            bits: 10,
            width: IntWidth::W32,
        }),
        U32,
        OriginId(0),
    );
    let elt = b_empty.op(
        e0,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: ex,
            r: ec10,
            ty: U32,
        },
        BOOL,
        OriginId(0),
    );
    b_empty.terminate(
        e0,
        RTerm::Switch {
            scrut: elt,
            scrut_ty: BOOL,
            cases: vec![],
            default: BlockTarget {
                block: e_merge,
                args: vec![ex],
            },
        },
    );
    let ep = b_empty.block_param(e_merge, U32, OriginId(0));
    b_empty.terminate(
        e_merge,
        RTerm::Goto(BlockTarget {
            block: e1,
            args: vec![],
        }),
    );
    b_empty.terminate(e1, RTerm::Return(Some(ec0)));
    let f_empty = b_empty.finish();
    f_empty.verify(&tbl).expect("empty switch func verifies");
    let w_empty = [AnchoredWitness::BoundsRemoved {
        block: e1,
        index: ep,
        length: ec10,
        fact: BoundsFact::Numeric(NumericBound {
            index_hi: 9,
            length_lo: 10,
        }),
    }];
    assert!(
        check_anchored(&w_empty, &f_empty, &tbl).is_err(),
        "empty Switch cases MUST NOT fabricate a `scrut == true` bound on default edge"
    );
}

fn build_signed_loop_trampoline_fixture(
    i32_ty: TypeId,
    u32_ty: TypeId,
    bool_ty: TypeId,
    guarded_sub: bool,
) -> (Func, [AnchoredWitness; 1]) {
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 3,
            local_hash: 493,
        },
        instantiation: 0,
    };
    let mut b = FuncBuilder::new(
        item,
        Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![i32_ty],
            result: u32_ty,
        },
    );
    let b0 = FuncBuilder::ENTRY;
    let (b_loop, b_use, b_sub_chk) = (b.block(), b.block(), b.block());
    let (b_sub, b_reset, b_tramp, b_exit) = (b.block(), b.block(), b.block(), b.block());
    let c_i32 = |b: &mut FuncBuilder, blk: RBlockId, bits: u128| {
        b.op(
            blk,
            OpKind::Const(ConstTree::Scalar {
                bits,
                width: IntWidth::W32,
            }),
            i32_ty,
            OriginId(0),
        )
    };
    let c_u32 = |b: &mut FuncBuilder, blk: RBlockId, bits: u128| {
        b.op(
            blk,
            OpKind::Const(ConstTree::Scalar {
                bits,
                width: IntWidth::W32,
            }),
            u32_ty,
            OriginId(0),
        )
    };
    let init = b.param(i32_ty, OriginId(0));
    let i0 = c_i32(&mut b, b0, 0);
    let gt0 = b.op(
        b0,
        OpKind::Binary {
            op: BinaryOp::Gt,
            l: init,
            r: i0,
            ty: i32_ty,
        },
        bool_ty,
        OriginId(0),
    );
    b.terminate(
        b0,
        RTerm::Switch {
            scrut: gt0,
            scrut_ty: bool_ty,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget {
                    block: b_exit,
                    args: vec![],
                },
            }],
            default: BlockTarget {
                block: b_loop,
                args: vec![init],
            },
        },
    );
    let p = b.block_param(b_loop, i32_ty, OriginId(0));
    let i8 = c_i32(&mut b, b_loop, 8);
    let gt8 = b.op(
        b_loop,
        OpKind::Binary {
            op: BinaryOp::Gt,
            l: p,
            r: i8,
            ty: i32_ty,
        },
        bool_ty,
        OriginId(0),
    );
    b.terminate(
        b_loop,
        RTerm::Switch {
            scrut: gt8,
            scrut_ty: bool_ty,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget {
                    block: b_use,
                    args: vec![],
                },
            }],
            default: BlockTarget {
                block: b_sub_chk,
                args: vec![],
            },
        },
    );
    let idx = b.op(
        b_use,
        OpKind::Cast {
            kind: mires_object::jir::semantic::CastKind::IntToInt,
            v: p,
            from: i32_ty,
            to: u32_ty,
        },
        u32_ty,
        OriginId(0),
    );
    let len10 = c_u32(&mut b, b_use, 10);
    b.terminate(b_use, RTerm::Return(Some(idx)));
    let i_guard = c_i32(&mut b, b_sub_chk, if guarded_sub { 9 } else { 1 });
    let gt_g = b.op(
        b_sub_chk,
        OpKind::Binary {
            op: BinaryOp::Gt,
            l: p,
            r: i_guard,
            ty: i32_ty,
        },
        bool_ty,
        OriginId(0),
    );
    b.terminate(
        b_sub_chk,
        RTerm::Switch {
            scrut: gt_g,
            scrut_ty: bool_ty,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget {
                    block: b_reset,
                    args: vec![],
                },
            }],
            default: BlockTarget {
                block: b_sub,
                args: vec![],
            },
        },
    );
    let i_step = c_i32(&mut b, b_sub, if guarded_sub { 9 } else { 10 });
    let p_sub = b.op(
        b_sub,
        OpKind::Binary {
            op: BinaryOp::Sub,
            l: p,
            r: i_step,
            ty: i32_ty,
        },
        i32_ty,
        OriginId(0),
    );
    b.terminate(
        b_sub,
        RTerm::Goto(BlockTarget {
            block: b_tramp,
            args: vec![p_sub],
        }),
    );
    let i1 = c_i32(&mut b, b_reset, 1);
    b.terminate(
        b_reset,
        RTerm::Goto(BlockTarget {
            block: b_tramp,
            args: vec![i1],
        }),
    );
    let tp = b.block_param(b_tramp, i32_ty, OriginId(0));
    b.terminate(
        b_tramp,
        RTerm::Goto(BlockTarget {
            block: b_loop,
            args: vec![tp],
        }),
    );
    let u0 = c_u32(&mut b, b_exit, 0);
    b.terminate(b_exit, RTerm::Return(Some(u0)));
    let w = [AnchoredWitness::BoundsRemoved {
        block: b_use,
        index: idx,
        length: len10,
        fact: BoundsFact::Numeric(NumericBound {
            index_hi: 8,
            length_lo: 10,
        }),
    }];
    (b.finish(), w)
}

#[test]
fn signed_loop_param_downward_guarded_step_through_merge_trampoline() {
    const I32: TypeId = TypeId(493);
    const U32: TypeId = TypeId(494);
    const BOOL: TypeId = TypeId(495);
    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(I32, true, 32));
    tbl.insert(mk_int_desc(U32, false, 32));
    tbl.insert(mk_bool_desc(BOOL));

    let (f_ok, w_ok) = build_signed_loop_trampoline_fixture(I32, U32, BOOL, true);
    f_ok.verify(&tbl).expect("guarded signed loop verifies");
    assert!(
        check_anchored(&w_ok, &f_ok, &tbl).is_ok(),
        "guarded downward signed loop step (p > 9 => p - 9 >= 1) + reset 1 must certify p as u32 <= 8"
    );

    let (f_bad, w_bad) = build_signed_loop_trampoline_fixture(I32, U32, BOOL, false);
    f_bad.verify(&tbl).expect("unguarded signed loop verifies");
    assert!(
        check_anchored(&w_bad, &f_bad, &tbl).is_err(),
        "unguarded downward signed step (p >= 9 => p - 10 can be -1!) MUST fail closed"
    );
}

#[test]
fn signed_isize_loop_param_across_same_width_i32_cast_certifies_bounds() {
    use mires_object::jir::semantic::CastKind;
    const ISIZE: TypeId = TypeId(496);
    const I32: TypeId = TypeId(497);
    const USIZE: TypeId = TypeId(498);
    const BOOL: TypeId = TypeId(499);
    let mut tbl = TypeTable::new();
    tbl.insert(mk_int_desc(ISIZE, true, 32));
    tbl.insert(mk_int_desc(I32, true, 32));
    tbl.insert(mk_int_desc(USIZE, false, 32));
    tbl.insert(mk_bool_desc(BOOL));

    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 496,
            },
            instantiation: 0,
        },
        Signature {
            arguments: Vec::new(),
            result: USIZE,
            abi: AbiSignature::default(),
        },
    );
    let b0 = FuncBuilder::ENTRY;
    let b_loop = b.block();
    let b_body = b.block();
    let b_exit = b.block();
    let zero = b.op(
        b0,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        ISIZE,
        OriginId(0),
    );
    b.terminate(
        b0,
        RTerm::Goto(BlockTarget {
            block: b_loop,
            args: vec![zero],
        }),
    );
    let i_param = b.block_param(b_loop, ISIZE, OriginId(0));
    let eight = b.op(
        b_loop,
        OpKind::Const(ConstTree::Scalar {
            bits: 8,
            width: IntWidth::W32,
        }),
        ISIZE,
        OriginId(0),
    );
    let cond = b.op(
        b_loop,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: i_param,
            r: eight,
            ty: ISIZE,
        },
        BOOL,
        OriginId(0),
    );
    b.terminate(
        b_loop,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: BOOL,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget {
                    block: b_exit,
                    args: Vec::new(),
                },
            }],
            default: BlockTarget {
                block: b_body,
                args: Vec::new(),
            },
        },
    );
    let i_as_i32 = b.op(
        b_body,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: i_param,
            from: ISIZE,
            to: I32,
        },
        I32,
        OriginId(0),
    );
    let one_i32 = b.op(
        b_body,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        I32,
        OriginId(0),
    );
    let next_i32 = b.op(
        b_body,
        OpKind::Binary {
            op: BinaryOp::AddUnchecked,
            l: i_as_i32,
            r: one_i32,
            ty: I32,
        },
        I32,
        OriginId(0),
    );
    let next_isize = b.op(
        b_body,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: next_i32,
            from: I32,
            to: ISIZE,
        },
        ISIZE,
        OriginId(0),
    );
    let idx = b.op(
        b_body,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: i_param,
            from: ISIZE,
            to: USIZE,
        },
        USIZE,
        OriginId(0),
    );
    let len8 = b.op(
        b_body,
        OpKind::Const(ConstTree::Scalar {
            bits: 8,
            width: IntWidth::W32,
        }),
        USIZE,
        OriginId(0),
    );
    b.terminate(
        b_body,
        RTerm::Goto(BlockTarget {
            block: b_loop,
            args: vec![next_isize],
        }),
    );
    let ret0 = b.op(
        b_exit,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        USIZE,
        OriginId(0),
    );
    b.terminate(b_exit, RTerm::Return(Some(ret0)));
    let f = b.finish();
    f.verify(&tbl).expect("isize loop verifies");
    let w = [AnchoredWitness::BoundsRemoved {
        block: b_body,
        index: idx,
        length: len8,
        fact: BoundsFact::Numeric(NumericBound {
            index_hi: 7,
            length_lo: 8,
        }),
    }];
    assert!(
        check_anchored(&w, &f, &tbl).is_ok(),
        "for i in 0..8isize stepping via isize -> i32 -> isize must certify idx <= 7 < 8"
    );
}
