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
    Signature, TypeId, UnaryOp,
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
            abi: AbiSignature::default(),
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
