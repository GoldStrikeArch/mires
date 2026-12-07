use std::collections::BTreeSet;

use super::classify::{analyze_func, is_stdlib_alloc_wrapper, ByteViewFuncCx};
use super::effects::{
    is_safe_std_drop_path, is_sealed_wide_vec_container, is_wrapper_aggregate,
    matches_exact_unscale_target, matches_unscale_target,
};
use super::origins::{
    collect_def_map, collect_unsigned_consts, collect_value_uses, collect_zero_consts,
    propagate_scalar_origins, ValueUses,
};
use super::reach::ByteViewReachPolicy;
use super::*;
use crate::analysis::reach::ReachPolicy;
use mires_jir_ssa::repr::{BlockTarget, Carrier, RBlock, SwitchCase, ValueDef};
use mires_jir_ssa::repr::{CellId, Op, OpKind, RBlockId, RCallee, RTerm, Root, ValueId};
use rcgjs_object::index_vec::IndexVec;
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::origin::OriginId;
use rcgjs_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
use rcgjs_object::jir::semantic::{BinaryOp, CastKind, ConstTree, UnaryOp};
use rcgjs_object::jir::types::{AdtKind, FloatWidth, IntWidth, TypeId, TypeKind, TypeTable};
use rcgjs_object::jir::types::{IntFacts, JsFacts, LayoutFacts, TypeDescriptor, VariantDescriptor};

fn make_desc(id: u128, kind: TypeKind, size: u64, int: Option<(bool, u32)>) -> TypeDescriptor {
    let id = TypeId(id);
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
        js: JsFacts {
            int: int.map(|(signed, bits)| IntFacts {
                signed,
                width: rcgjs_object::jir::types::IntWidth::from_bits(bits).unwrap(),
            }),
            is_indirect: false,
            needs_clone: false,
            peeled: id,
            transparent: None,
            crosses_transparent_union: false,
            enum_repr: None,
            unsized_tail: None,
            byte_element: matches!(int, Some((_, 8))),
            pointer_form: None,
            fields: Vec::new(),
        },
    }
}

fn make_func(values: Vec<TypeId>, blocks: Vec<RBlock>) -> Func {
    Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 999,
                local_hash: 1,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: Vec::new(),
            result: TypeId(0),
            abi: AbiSignature::default(),
        },
        values: values
            .into_iter()
            .map(|ty| ValueDef {
                ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            })
            .collect(),
        cells: IndexVec::new(),
        blocks: IndexVec::from(blocks),
    }
}

fn op(res: Option<u32>, kind: OpKind) -> Op {
    Op {
        result: res.map(ValueId),
        kind,
        origin: OriginId(0),
    }
}

#[test]
fn reachable_blocks_does_not_misfold_int_not_signed_cmp_or_float_cmp() {
    let mut table = TypeTable::new();
    let t_bool = TypeId(0);
    let t_u8 = TypeId(1);
    let t_i32 = TypeId(2);
    let t_f64 = TypeId(3);
    table.insert(make_desc(0, TypeKind::Bool, 1, None));
    table.insert(make_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W8,
        },
        1,
        Some((false, 8)),
    ));
    table.insert(make_desc(
        2,
        TypeKind::Integer {
            signed: true,
            width: rcgjs_object::jir::types::IntWidth::W32,
        },
        4,
        Some((true, 32)),
    ));
    table.insert(make_desc(
        3,
        TypeKind::Float(rcgjs_object::jir::types::FloatWidth::F64),
        8,
        None,
    ));

    // Case 1: `!0u8 == 255u8` must NOT fold `!0u8` to `1` and kill the true branch (bb1).
    let f_not = make_func(
        vec![t_u8, t_u8, t_u8, t_bool],
        vec![
            RBlock {
                params: vec![],
                plain_ops: vec![
                    op(
                        Some(0),
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
                    ),
                    op(
                        Some(1),
                        OpKind::Unary {
                            op: UnaryOp::Not,
                            v: ValueId(0),
                            ty: t_u8,
                        },
                    ),
                    op(
                        Some(2),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 255,
                            bytes: 1,
                        }),
                    ),
                    op(
                        Some(3),
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: ValueId(1),
                            r: ValueId(2),
                            ty: t_u8,
                        },
                    ),
                ],
                term: RTerm::Switch {
                    scrut: ValueId(3),
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(0, RBlockId(2))],
                    default: BlockTarget::bare(RBlockId(1)),
                },
            },
            RBlock {
                params: vec![],
                plain_ops: vec![],
                term: RTerm::Return(None),
            },
            RBlock {
                params: vec![],
                plain_ops: vec![],
                term: RTerm::Return(None),
            },
        ],
    );
    let r_not = reachable_blocks(&f_not, &table);
    assert!(
        r_not.contains(&RBlockId(1)),
        "!0u8 branch must remain reachable"
    );
    assert!(r_not.contains(&RBlockId(2)));

    // Case 2: `-1i32 < 0i32` must NOT fold unsigned (0xffffffff < 0 => false) and kill bb1.
    let f_signed = make_func(
        vec![t_i32, t_i32, t_bool],
        vec![
            RBlock {
                params: vec![],
                plain_ops: vec![
                    op(
                        Some(0),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 0xffff_ffff,
                            bytes: 4,
                        }),
                    ),
                    op(
                        Some(1),
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                    ),
                    op(
                        Some(2),
                        OpKind::Binary {
                            op: BinaryOp::Lt,
                            l: ValueId(0),
                            r: ValueId(1),
                            ty: t_i32,
                        },
                    ),
                ],
                term: RTerm::Switch {
                    scrut: ValueId(2),
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(0, RBlockId(2))],
                    default: BlockTarget::bare(RBlockId(1)),
                },
            },
            RBlock {
                params: vec![],
                plain_ops: vec![],
                term: RTerm::Return(None),
            },
            RBlock {
                params: vec![],
                plain_ops: vec![],
                term: RTerm::Return(None),
            },
        ],
    );
    let r_signed = reachable_blocks(&f_signed, &table);
    assert!(
        r_signed.contains(&RBlockId(1)),
        "-1i32 < 0 branch must remain reachable"
    );

    // Case 3: `-1.0f64 < 0.0f64` must NOT fold IEEE bits unsigned and kill bb1.
    let f_float = make_func(
        vec![t_f64, t_f64, t_bool],
        vec![
            RBlock {
                params: vec![],
                plain_ops: vec![
                    op(
                        Some(0),
                        OpKind::Const(ConstTree::Scalar {
                            bits: u128::from((-1.0f64).to_bits()),
                            bytes: 8,
                        }),
                    ),
                    op(
                        Some(1),
                        OpKind::Const(ConstTree::Scalar {
                            bits: u128::from(0.0f64.to_bits()),
                            bytes: 8,
                        }),
                    ),
                    op(
                        Some(2),
                        OpKind::Binary {
                            op: BinaryOp::Lt,
                            l: ValueId(0),
                            r: ValueId(1),
                            ty: t_f64,
                        },
                    ),
                ],
                term: RTerm::Switch {
                    scrut: ValueId(2),
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(0, RBlockId(2))],
                    default: BlockTarget::bare(RBlockId(1)),
                },
            },
            RBlock {
                params: vec![],
                plain_ops: vec![],
                term: RTerm::Return(None),
            },
            RBlock {
                params: vec![],
                plain_ops: vec![],
                term: RTerm::Return(None),
            },
        ],
    );
    let r_float = reachable_blocks(&f_float, &table);
    assert!(
        r_float.contains(&RBlockId(1)),
        "-1.0f64 < 0.0 branch must remain reachable"
    );
}

#[test]
fn user_enum_named_some_is_not_treated_as_stdlib_wrapper() {
    let mut interns = Interns::default();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let mut table = TypeTable::new();
    let std_crate = 100u64;
    let user_crate = 999u64;
    let std_crates = BTreeSet::from([std_crate]);

    let make_opt = |id: u128, crate_id: u64| {
        make_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id,
                    local_hash: 42,
                },
                args: vec![],
                kind: rcgjs_object::jir::types::AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: vec![],
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: vec![],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: rcgjs_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            8,
            None,
        )
    };
    table.insert(make_opt(0, std_crate));
    table.insert(make_opt(1, user_crate));

    assert!(is_wrapper_aggregate(
        &table,
        &interns,
        TypeId(0),
        &std_crates
    ));
    assert!(!is_wrapper_aggregate(
        &table,
        &interns,
        TypeId(1),
        &std_crates
    ));
}

#[test]
fn propagate_scalar_origins_intersects_phi_and_cell_paths() {
    let mut table = TypeTable::new();
    let t_u8 = TypeId(0);
    let t_u8_ptr = TypeId(1);
    let t_bool = TypeId(2);
    let t_u32 = TypeId(3);
    let t_f32 = TypeId(4);
    let t_f32_ptr = TypeId(5);
    table.insert(make_desc(
        0,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W8,
        },
        1,
        None,
    ));
    table.insert(make_desc(
        1,
        TypeKind::RawPointer {
            pointee: t_u8,
            mutable: false,
        },
        8,
        None,
    ));
    table.insert(make_desc(2, TypeKind::Bool, 1, None));
    table.insert(make_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W32,
        },
        4,
        None,
    ));
    table.insert(make_desc(
        4,
        TypeKind::Float(rcgjs_object::jir::types::FloatWidth::F32),
        4,
        None,
    ));
    table.insert(make_desc(
        5,
        TypeKind::RawPointer {
            pointee: t_f32,
            mutable: false,
        },
        8,
        None,
    ));

    let u32_origin = ScalarOrigin::Int {
        width: WideIntWidth::W32,
        signed: false,
    };

    // bb0 switches to bb1 (passing v1 = scalar_scale(u32)) or bb2 (passing v2 = non-scale ptr)
    // both jumping to bb3(v3: *const u8). Must-intersection collapses v3 to unknown (absent).
    let f_phi = make_func(
        vec![t_bool, t_u8_ptr, t_u8_ptr, t_u8_ptr],
        vec![
            RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![],
                term: RTerm::Switch {
                    scrut: ValueId(0),
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(0, RBlockId(2))],
                    default: BlockTarget::bare(RBlockId(1)),
                },
            },
            RBlock {
                params: vec![],
                plain_ops: vec![],
                term: RTerm::Goto(BlockTarget::new(RBlockId(3), vec![ValueId(1)])),
            },
            RBlock {
                params: vec![],
                plain_ops: vec![],
                term: RTerm::Goto(BlockTarget::new(RBlockId(3), vec![ValueId(2)])),
            },
            RBlock {
                params: vec![ValueId(3)],
                plain_ops: vec![],
                term: RTerm::Return(None),
            },
        ],
    );
    let reached = reachable_blocks(&f_phi, &table);
    let origins = propagate_scalar_origins(
        &f_phi,
        &reached,
        &table,
        &[(ValueId(1), ScalarView::IntOrChar(u32_origin))],
    );
    assert_eq!(origins[ValueId(1)], Some(u32_origin));
    assert_eq!(
        origins[ValueId(3)],
        None,
        "phi joining u32-scaled ptr with unknown ptr must collapse to Top"
    );

    // Hardening check: casting a u32-scaled pointer to *const f32 must NOT match u32 origin.
    assert!(!matches_unscale_target(
        &table,
        t_f32_ptr,
        Some(4),
        Some(u32_origin)
    ));
    let t_u32_ptr = TypeId(6);
    table.insert(make_desc(
        6,
        TypeKind::RawPointer {
            pointee: t_u32,
            mutable: false,
        },
        8,
        None,
    ));
    assert!(matches_unscale_target(
        &table,
        t_u32_ptr,
        Some(4),
        Some(u32_origin)
    ));
}

#[test]
fn sealed_wide_vec_container_enforces_std_identity_and_element_match() {
    let mut interns = Interns::default();
    let s_vec = interns.intern_str("Vec");
    let mut table = TypeTable::new();
    let std_crate = 100u64;
    let user_crate = 999u64;
    let std_crates = BTreeSet::from([std_crate]);

    let t_u8 = TypeId(0);
    let t_u16 = TypeId(1);
    let t_i16 = TypeId(2);
    let t_u32 = TypeId(3);
    let t_f32 = TypeId(4);
    let t_f64 = TypeId(5);
    let t_rc_like = TypeId(6);
    table.insert(make_desc(
        0,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W8,
        },
        1,
        Some((false, 8)),
    ));
    table.insert(make_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W16,
        },
        2,
        Some((false, 16)),
    ));
    table.insert(make_desc(
        2,
        TypeKind::Integer {
            signed: true,
            width: rcgjs_object::jir::types::IntWidth::W16,
        },
        2,
        Some((true, 16)),
    ));
    table.insert(make_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W32,
        },
        4,
        Some((false, 32)),
    ));
    table.insert(make_desc(
        4,
        TypeKind::Float(rcgjs_object::jir::types::FloatWidth::F32),
        4,
        None,
    ));
    table.insert(make_desc(
        5,
        TypeKind::Float(rcgjs_object::jir::types::FloatWidth::F64),
        8,
        None,
    ));
    table.insert(make_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 77,
            },
            args: vec![],
            kind: rcgjs_object::jir::types::AdtKind::Struct {
                name: rcgjs_object::jir::StrId(0),
                fields: vec![],
            },
            meta: rcgjs_object::jir::types::AdtMeta::default(),
        },
        4,
        None,
    ));

    let make_vec = |id: u128, crate_id: u64, elem: TypeId| {
        make_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id,
                    local_hash: 10,
                },
                args: vec![elem],
                kind: rcgjs_object::jir::types::AdtKind::Struct {
                    name: s_vec,
                    fields: vec![],
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            24,
            None,
        )
    };
    let v_u8 = TypeId(10);
    let v_u16 = TypeId(11);
    let v_i16 = TypeId(12);
    let v_u32 = TypeId(13);
    let v_f32 = TypeId(14);
    let v_rc = TypeId(15);
    let v_user_u16 = TypeId(16);
    table.insert(make_vec(10, std_crate, t_u8));
    table.insert(make_vec(11, std_crate, t_u16));
    table.insert(make_vec(12, std_crate, t_i16));
    table.insert(make_vec(13, std_crate, t_u32));
    table.insert(make_vec(14, std_crate, t_f32));
    table.insert(make_vec(15, std_crate, t_rc_like));
    table.insert(make_vec(16, user_crate, t_u16));

    let u16_origin = ScalarOrigin::Int {
        width: WideIntWidth::W16,
        signed: false,
    };
    // Scalar u16 origin only seals into std Vec<u16>.
    assert!(is_sealed_wide_vec_container(
        &table,
        &interns,
        v_u16,
        &std_crates,
        2,
        t_u16,
        Some(u16_origin)
    ));
    assert!(!is_sealed_wide_vec_container(
        &table,
        &interns,
        v_i16,
        &std_crates,
        2,
        t_u16,
        Some(u16_origin)
    ));
    assert!(!is_sealed_wide_vec_container(
        &table,
        &interns,
        v_u8,
        &std_crates,
        2,
        t_u16,
        Some(u16_origin)
    ));
    assert!(!is_sealed_wide_vec_container(
        &table,
        &interns,
        v_user_u16,
        &std_crates,
        2,
        t_u16,
        Some(u16_origin)
    ));
    // Float f32 only seals into std Vec<f32>, never Vec<u32> or Vec<RcLike>.
    assert!(is_sealed_wide_vec_container(
        &table,
        &interns,
        v_f32,
        &std_crates,
        4,
        t_f32,
        None
    ));
    assert!(!is_sealed_wide_vec_container(
        &table,
        &interns,
        v_u32,
        &std_crates,
        4,
        t_f32,
        None
    ));
    assert!(!is_sealed_wide_vec_container(
        &table,
        &interns,
        v_rc,
        &std_crates,
        4,
        t_f32,
        None
    ));
    // Non-scalar 4-byte Rc-like seals into std Vec<RcLike>, never Vec<u32> or Vec<f32>.
    assert!(is_sealed_wide_vec_container(
        &table,
        &interns,
        v_rc,
        &std_crates,
        4,
        t_rc_like,
        None
    ));
    assert!(!is_sealed_wide_vec_container(
        &table,
        &interns,
        v_u32,
        &std_crates,
        4,
        t_rc_like,
        None
    ));
    assert!(!is_sealed_wide_vec_container(
        &table,
        &interns,
        v_f32,
        &std_crates,
        4,
        t_rc_like,
        None
    ));
    // 8-byte float mismatch rejected.
    assert!(!is_sealed_wide_vec_container(
        &table,
        &interns,
        v_f32,
        &std_crates,
        8,
        t_f64,
        None
    ));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "constructs synthetic JIR fixtures for unscale, aligned copy, and local-scalar byte copy"
)]
fn same_origin_aligned_copy_and_unscale_cast_do_not_escape_and_local_scalar_byte_copy_detected() {
    use mires_jir_ssa::repr::CellDef;

    let mut interns = Interns::default();
    let sym_copy = interns.intern_str("copy_nonoverlapping");
    let t_u8 = TypeId(0);
    let t_u16 = TypeId(1);
    let t_u32 = TypeId(2);
    let t_u8_ptr = TypeId(3);
    let t_u8_mut_ptr = TypeId(4);
    let t_u16_ptr = TypeId(5);
    let t_u16_mut_ptr = TypeId(6);
    let t_u32_ptr = TypeId(7);

    interns.types.insert(make_desc(
        0,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W8,
        },
        1,
        Some((false, 8)),
    ));
    interns.types.insert(make_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W16,
        },
        2,
        Some((false, 16)),
    ));
    interns.types.insert(make_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W32,
        },
        4,
        Some((false, 32)),
    ));
    interns.types.insert(make_desc(
        3,
        TypeKind::RawPointer {
            pointee: t_u8,
            mutable: false,
        },
        4,
        None,
    ));
    interns.types.insert(make_desc(
        4,
        TypeKind::RawPointer {
            pointee: t_u8,
            mutable: true,
        },
        4,
        None,
    ));
    interns.types.insert(make_desc(
        5,
        TypeKind::RawPointer {
            pointee: t_u16,
            mutable: false,
        },
        4,
        None,
    ));
    interns.types.insert(make_desc(
        6,
        TypeKind::RawPointer {
            pointee: t_u16,
            mutable: true,
        },
        4,
        None,
    ));
    interns.types.insert(make_desc(
        7,
        TypeKind::RawPointer {
            pointee: t_u32,
            mutable: false,
        },
        4,
        None,
    ));

    // Case 1: encoding_rs-style `u16::from_le_bytes` local-scalar `copy_nonoverlapping(src_u8, &mut local_u16 as *mut u8, 2)`.
    let mut f_le = make_func(
        vec![t_u8_ptr, t_u16, t_u16_mut_ptr, t_u8_mut_ptr, t_u32, t_u16],
        vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                op(None, OpKind::CellAlloc(CellId(0))),
                op(
                    Some(1),
                    OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 2 }),
                ),
                op(
                    None,
                    OpKind::CellStore {
                        cell: CellId(0),
                        v: ValueId(1),
                    },
                ),
                op(
                    Some(2),
                    OpKind::RawView {
                        root: Root::Cell(CellId(0)),
                        path: vec![],
                        mutable: true,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: t_u16_mut_ptr,
                        to: t_u8_mut_ptr,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
                ),
                op(
                    None,
                    OpKind::Intrinsic {
                        name: sym_copy,
                        types: vec![t_u8],
                        args: vec![ValueId(0), ValueId(3), ValueId(4)],
                        fallback: None,
                        track_caller: rcgjs_object::jir::CallerLocation::default(),
                    },
                ),
                op(Some(5), OpKind::CellLoad(CellId(0))),
            ],
            term: RTerm::Return(Some(ValueId(5))),
        }],
    );
    f_le.cells.push(CellDef {
        ty: t_u16,
        origin: OriginId(0),
        boxed: true,
    });
    let hits = find_local_scalar_byte_copies(&f_le, &interns);
    assert_eq!(hits.len(), 1, "expected 1 local scalar byte copy: {hits:?}");
    assert_eq!(hits[0].cast_val, ValueId(3));
    assert_eq!(hits[0].cell, CellId(0));
    assert_eq!(hits[0].kind, LocalScalarByteCopyKind::LoadFromBytes);
    assert_eq!(hits[0].bits, 16);
    assert!(!hits[0].signed);
    assert_eq!(hits[0].width, 2);

    // Wrong byte count (3 != 2) must be rejected.
    let mut f_bad_count = f_le.clone();
    f_bad_count.blocks[RBlockId(0)].plain_ops[5] = op(
        Some(4),
        OpKind::Const(ConstTree::Scalar { bits: 3, bytes: 4 }),
    );
    assert!(find_local_scalar_byte_copies(&f_bad_count, &interns).is_empty());

    // Case 2: same-origin aligned `copy_nonoverlapping` (`*const u16 -> *const u8` into
    // `*mut u16 -> *mut u8`, count = 4) and direct `PtrToPtr` cast back to `*const u16`
    // are already lowered cleanly without `scale_scalar` -> must NOT escape.
    let f_same = make_func(
        vec![
            t_u16_ptr,
            t_u16_mut_ptr,
            t_u8_ptr,
            t_u8_mut_ptr,
            t_u32,
            t_u16_ptr,
        ],
        vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_u16_ptr,
                        to: t_u8_ptr,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: t_u16_mut_ptr,
                        to: t_u8_mut_ptr,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
                ),
                op(
                    None,
                    OpKind::Intrinsic {
                        name: sym_copy,
                        types: vec![t_u8],
                        args: vec![ValueId(2), ValueId(3), ValueId(4)],
                        fallback: None,
                        track_caller: rcgjs_object::jir::CallerLocation::default(),
                    },
                ),
                op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: t_u8_ptr,
                        to: t_u16_ptr,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }],
    );
    let reached = reachable_blocks(&f_same, &interns.types);
    let ValueUses {
        uses,
        cell_reads,
        cell_has_view,
    } = collect_value_uses(&f_same, &reached);
    let def_map = collect_def_map(&f_same, &reached);
    let zero_consts = collect_zero_consts(&f_same, &reached);
    let u_consts = collect_unsigned_consts(&f_same, &interns.types, &reached);
    let u16_orig = ScalarOrigin::Int {
        width: WideIntWidth::W16,
        signed: false,
    };
    let scalar_origins = propagate_scalar_origins(
        &f_same,
        &reached,
        &interns.types,
        &[
            (ValueId(2), ScalarView::IntOrChar(u16_orig)),
            (ValueId(3), ScalarView::IntOrChar(u16_orig)),
        ],
    );
    let empty_items = BTreeMap::new();
    let empty_std = BTreeSet::new();
    // Verify via `matches_exact_unscale_target` and `copy_nonoverlapping` handling:
    assert!(matches_exact_unscale_target(
        &interns.types,
        t_u16_ptr,
        t_u16,
        2,
        Some(u16_orig)
    ));
    assert!(!matches_exact_unscale_target(
        &interns.types,
        t_u32_ptr,
        t_u16,
        2,
        Some(u16_orig)
    ));
    let dummy_link = LinkItem {
        name: JsName::new("f_same".to_owned()),
        kind: rcgjs_object::item::ItemKind::Fn,
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: rcgjs_object::item::Linkage::internal(),
        debug_path: "demo::f_same".to_owned(),
        crate_name: "demo".to_owned(),
        order: None,
        map: rcgjs_object::object::ItemMap::default(),
        dts: None,
        optimization: rcgjs_object::item::OptimizationInfo::default(),
        allocator_provider: rcgjs_object::item::AllocatorProvider::default(),
        jir: rcgjs_object::item::LinkJir::default(),
    };
    let cx = ByteViewFuncCx {
        item: &dummy_link,
        func: &f_same,
        table: &interns.types,
        interns: &interns,
        items: &empty_items,
        std_crate_ids: &empty_std,
        in_stdlib_alloc: false,
        reached,
        def_map,
        uses,
        cell_reads,
        cell_has_view,
        zero_consts,
        u_consts,
        scalar_origins,
        debug: false,
    };
    assert_eq!(
        cx.scale_value_escapes(ValueId(2), 2, t_u16, Some(u16_orig)),
        None,
        "same-origin aligned copy_nonoverlapping + exact unscale cast must not escape"
    );
    assert_eq!(
        cx.scale_value_escapes(ValueId(3), 2, t_u16, Some(u16_orig)),
        None
    );

    // Phase-2 verified local-scalar byte copy: `f_le` (plain byte ptr -> local u16) is
    // lowered inline to bitwise LE loads/stores by `ptr.rs` + `intrinsics.rs`, so it must be
    // excluded from `scalar_byte_views` and allow `elide_scale_scalar = true`.
    let le_hazards = analyze_func(
        &dummy_link,
        &f_le,
        &interns,
        &empty_items,
        &empty_std,
        false,
    );
    assert!(!le_hazards.raw_byte_derefs);
    assert!(
        !le_hazards.scalar_byte_views,
        "verified local_scalar_byte_copy must be excluded from scalar_byte_views in Phase 2"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "self-contained MIR fixture covering positive and fail-closed cases"
)]
fn local_scalar_byte_copy_supports_partial_u64_store_multi_cast_and_rejects_escapes() {
    use mires_jir_ssa::repr::CellDef;
    let mut interns = Interns::new();
    let sym_copy = interns.intern_str("copy_nonoverlapping");
    let t_u8 = TypeId(0);
    let t_u64 = TypeId(1);
    let t_u32 = TypeId(2);
    let t_u8_mut_ptr = TypeId(3);
    let t_u8_ptr = TypeId(4);
    let t_u64_ptr = TypeId(5);
    let t_u64_mut_ptr = TypeId(6);
    let t_f64 = TypeId(7);
    let t_f64_ptr = TypeId(8);

    interns.types.insert(make_desc(
        0,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W8,
        },
        1,
        Some((false, 8)),
    ));
    interns.types.insert(make_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W64,
        },
        8,
        Some((false, 64)),
    ));
    interns.types.insert(make_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W32,
        },
        4,
        Some((false, 32)),
    ));
    for (id, pointee, mutable) in [
        (3, t_u8, true),
        (4, t_u8, false),
        (5, t_u64, false),
        (6, t_u64, true),
        (8, t_f64, false),
    ] {
        interns.types.insert(make_desc(
            id,
            TypeKind::RawPointer { pointee, mutable },
            4,
            None,
        ));
    }
    interns.types.insert(make_desc(
        7,
        TypeKind::Float(rcgjs_object::jir::types::FloatWidth::F64),
        8,
        None,
    ));

    let dummy_link = LinkItem {
        name: JsName::new("zmij_store".to_owned()),
        kind: rcgjs_object::item::ItemKind::Fn,
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: rcgjs_object::item::Linkage::internal(),
        debug_path: "demo::zmij_store".to_owned(),
        crate_name: "demo".to_owned(),
        order: None,
        map: rcgjs_object::object::ItemMap::default(),
        dts: None,
        optimization: rcgjs_object::item::OptimizationInfo::default(),
        allocator_provider: rcgjs_object::item::AllocatorProvider::default(),
        jir: rcgjs_object::item::LinkJir::default(),
    };

    // 1. Partial prefix StoreToBytes (`copy_count = 5` on local `u64`, as in `zmij`).
    let mut f_partial = make_func(
        vec![t_u8_mut_ptr, t_u64, t_u64_ptr, t_u8_ptr, t_u32],
        vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                op(None, OpKind::CellAlloc(CellId(0))),
                op(
                    None,
                    OpKind::CellStore {
                        cell: CellId(0),
                        v: ValueId(1),
                    },
                ),
                op(
                    Some(2),
                    OpKind::RawView {
                        root: Root::Cell(CellId(0)),
                        path: vec![],
                        mutable: false,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: t_u64_ptr,
                        to: t_u8_ptr,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Const(ConstTree::Scalar { bits: 5, bytes: 4 }),
                ),
                op(
                    None,
                    OpKind::Intrinsic {
                        name: sym_copy,
                        types: vec![t_u8],
                        args: vec![ValueId(3), ValueId(0), ValueId(4)],
                        fallback: None,
                        track_caller: rcgjs_object::jir::CallerLocation::default(),
                    },
                ),
            ],
            term: RTerm::Return(None),
        }],
    );
    f_partial.cells.push(CellDef {
        ty: t_u64,
        origin: OriginId(0),
        boxed: true,
    });
    let hits = find_local_scalar_byte_copies(&f_partial, &interns);
    assert_eq!(hits.len(), 1, "expected partial u64 store hit: {hits:?}");
    assert_eq!(hits[0].kind, LocalScalarByteCopyKind::StoreToBytes);
    assert_eq!(hits[0].width, 8);
    assert_eq!(hits[0].copy_count, 5);
    assert_eq!(hits[0].bits, 64);
    let partial_hazards = analyze_func(
        &dummy_link,
        &f_partial,
        &interns,
        &BTreeMap::new(),
        &BTreeSet::new(),
        false,
    );
    assert!(!partial_hazards.raw_byte_derefs && !partial_hazards.scalar_byte_views);

    // 2. Fail-closed: `copy_count = 0` or `9` (> width) MUST be rejected.
    for bad in [0u128, 9u128] {
        let mut f_bad = f_partial.clone();
        f_bad.blocks[RBlockId(0)].plain_ops[4] = op(
            Some(4),
            OpKind::Const(ConstTree::Scalar {
                bits: bad,
                bytes: 4,
            }),
        );
        assert!(
            find_local_scalar_byte_copies(&f_bad, &interns).is_empty(),
            "count {bad} must fail closed"
        );
    }

    // 3. Fail-closed: partial LoadFromBytes (`5 != 8`) MUST be rejected.
    let mut f_partial_load = make_func(
        vec![t_u8_ptr, t_u64_mut_ptr, t_u8_mut_ptr, t_u32],
        vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                op(None, OpKind::CellAlloc(CellId(0))),
                op(
                    Some(1),
                    OpKind::RawView {
                        root: Root::Cell(CellId(0)),
                        path: vec![],
                        mutable: true,
                    },
                ),
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: t_u64_mut_ptr,
                        to: t_u8_mut_ptr,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Const(ConstTree::Scalar { bits: 5, bytes: 4 }),
                ),
                op(
                    None,
                    OpKind::Intrinsic {
                        name: sym_copy,
                        types: vec![t_u8],
                        args: vec![ValueId(0), ValueId(2), ValueId(3)],
                        fallback: None,
                        track_caller: rcgjs_object::jir::CallerLocation::default(),
                    },
                ),
            ],
            term: RTerm::Return(None),
        }],
    );
    f_partial_load.cells.push(CellDef {
        ty: t_u64,
        origin: OriginId(0),
        boxed: true,
    });
    assert!(find_local_scalar_byte_copies(&f_partial_load, &interns).is_empty());

    // 4. Fail-closed: sibling RawView of the same cell escaping to Return rejects the cell.
    let mut f_escape = f_partial.clone();
    f_escape.values.push(ValueDef {
        ty: t_u64_ptr,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    });
    f_escape.blocks[RBlockId(0)].plain_ops.push(op(
        Some(5),
        OpKind::RawView {
            root: Root::Cell(CellId(0)),
            path: vec![],
            mutable: false,
        },
    ));
    f_escape.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(5)));
    assert!(find_local_scalar_byte_copies(&f_escape, &interns).is_empty());

    // 5. Multi-cast on the same cell (two non-escaping casts, both in StoreToBytes) succeeds.
    let mut f_multi = f_partial.clone();
    f_multi.values.push(ValueDef {
        ty: t_u64_ptr,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    });
    f_multi.values.push(ValueDef {
        ty: t_u8_ptr,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    });
    f_multi.blocks[RBlockId(0)].plain_ops.extend([
        op(
            Some(5),
            OpKind::RawView {
                root: Root::Cell(CellId(0)),
                path: vec![],
                mutable: false,
            },
        ),
        op(
            Some(6),
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: ValueId(5),
                from: t_u64_ptr,
                to: t_u8_ptr,
            },
        ),
        op(
            None,
            OpKind::Intrinsic {
                name: sym_copy,
                types: vec![t_u8],
                args: vec![ValueId(6), ValueId(0), ValueId(4)],
                fallback: None,
                track_caller: rcgjs_object::jir::CallerLocation::default(),
            },
        ),
    ]);
    assert_eq!(find_local_scalar_byte_copies(&f_multi, &interns).len(), 2);

    // 6. Fail-closed: float (`f64`) local cell is NOT lowered by integer LE path.
    let mut f_float = make_func(
        vec![t_u8_mut_ptr, t_f64, t_f64_ptr, t_u8_ptr, t_u32],
        vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                op(None, OpKind::CellAlloc(CellId(0))),
                op(
                    None,
                    OpKind::CellStore {
                        cell: CellId(0),
                        v: ValueId(1),
                    },
                ),
                op(
                    Some(2),
                    OpKind::RawView {
                        root: Root::Cell(CellId(0)),
                        path: vec![],
                        mutable: false,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: t_f64_ptr,
                        to: t_u8_ptr,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Const(ConstTree::Scalar { bits: 8, bytes: 4 }),
                ),
                op(
                    None,
                    OpKind::Intrinsic {
                        name: sym_copy,
                        types: vec![t_u8],
                        args: vec![ValueId(3), ValueId(0), ValueId(4)],
                        fallback: None,
                        track_caller: rcgjs_object::jir::CallerLocation::default(),
                    },
                ),
            ],
            term: RTerm::Return(None),
        }],
    );
    f_float.cells.push(CellDef {
        ty: t_f64,
        origin: OriginId(0),
        boxed: true,
    });
    assert!(find_local_scalar_byte_copies(&f_float, &interns).is_empty());
}

#[test]
fn dead_typed_swap_fallback_is_not_enqueued_and_std_paths_require_auth() {
    assert!(intrinsic_never_uses_fallback("typed_swap_nonoverlapping"));
    assert!(intrinsic_never_uses_fallback("copy_nonoverlapping"));
    assert!(intrinsic_never_uses_fallback("read_via_copy"));
    assert!(!intrinsic_never_uses_fallback("unknown_fallback_intrinsic"));

    let make_link = |name: &str, crate_name: &str, debug_path: &str, crate_id: u64| LinkItem {
        name: JsName::new(name.to_owned()),
        kind: rcgjs_object::item::ItemKind::Fn,
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: rcgjs_object::item::Linkage::internal(),
        debug_path: debug_path.to_owned(),
        crate_name: crate_name.to_owned(),
        order: None,
        map: rcgjs_object::object::ItemMap::default(),
        dts: None,
        optimization: rcgjs_object::item::OptimizationInfo::default(),
        allocator_provider: rcgjs_object::item::AllocatorProvider::default(),
        jir: {
            let body =
                rcgjs_object::jir::semantic::Body::Function(rcgjs_object::jir::semantic::FnBody {
                    item: rcgjs_object::jir::semantic::ItemId {
                        definition: DefinitionId {
                            crate_id,
                            local_hash: 1,
                        },
                        instantiation: 1,
                    },
                    locals: rcgjs_object::index_vec::IndexVec::new(),
                    blocks: rcgjs_object::index_vec::IndexVec::new(),
                    semantic: rcgjs_object::jir::semantic::BodySemantic::Ordinary,
                    signature: Signature {
                        arguments: vec![],
                        result: TypeId(0),
                        abi: AbiSignature::default(),
                    },
                });
            let summary = rcgjs_object::jir::summary::ItemSummary::synthetic_available(
                JsName::from(name),
                Some(body.item()),
            );
            rcgjs_object::item::LinkJir::from_decoded(
                summary,
                body,
                rcgjs_object::jir::origin::OriginTable::empty(rcgjs_object::jir::interns::StrId(0)),
                std::sync::Arc::new(Interns::default()),
                crate::opts::StrRepr::Bytes,
            )
        },
    };

    let std_ids = BTreeSet::from([42u64]);
    let std_global = make_link(
        "alloc_global",
        "alloc",
        "<std::alloc::Global as core::alloc::Allocator>::allocate",
        42,
    );
    let user_spoof = make_link(
        "user_global",
        "evil_user",
        "<std::alloc::Global as core::alloc::Allocator>::allocate",
        999,
    );
    assert!(is_stdlib_alloc_wrapper(&std_global, &std_ids));
    assert!(
        !is_stdlib_alloc_wrapper(&user_spoof, &std_ids),
        "unauthenticated user crate must NOT be treated as stdlib alloc wrapper"
    );
    assert!(is_safe_std_drop_path(
        "std::ptr::drop_in_place<std::vec::Vec<u8>>"
    ));
    assert!(!is_safe_std_drop_path(
        "user_crate::ptr::drop_in_place<user_crate::vec::Vec<u8>>"
    ));

    // Verify `ByteViewReachPolicy::expand` skips `fallback` on `typed_swap_nonoverlapping`
    // while still enqueueing `fallback` on an unknown intrinsic.
    let mut interns = Interns::new();
    let sym_typed_swap = interns.intern_str("typed_swap_nonoverlapping");
    let sym_unknown = interns.intern_str("custom_fallback_intrinsic");
    let fb_name_str = "core$ptr$swap_nonoverlapping$h0123456789abcdef";
    let sym_fb = interns.intern_str(fb_name_str);
    let fb_ref = rcgjs_object::jir::semantic::DirectItemRef {
        item: rcgjs_object::jir::semantic::ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 77,
            },
            instantiation: 1,
        },
        link_name: sym_fb,
    };
    let caller_native_name = JsName::new("caller_native".to_owned());
    let caller_unknown_name = JsName::new("caller_unknown".to_owned());
    let fb_js_name = JsName::new(fb_name_str.to_owned());

    let f_native = make_func(
        vec![],
        vec![RBlock {
            params: vec![],
            plain_ops: vec![op(
                None,
                OpKind::Intrinsic {
                    name: sym_typed_swap,
                    types: vec![],
                    args: vec![],
                    fallback: Some(fb_ref),
                    track_caller: rcgjs_object::jir::CallerLocation::default(),
                },
            )],
            term: RTerm::Return(None),
        }],
    );
    let f_unknown = make_func(
        vec![],
        vec![RBlock {
            params: vec![],
            plain_ops: vec![op(
                None,
                OpKind::Intrinsic {
                    name: sym_unknown,
                    types: vec![],
                    args: vec![],
                    fallback: Some(fb_ref),
                    track_caller: rcgjs_object::jir::CallerLocation::default(),
                },
            )],
            term: RTerm::Return(None),
        }],
    );

    let shared_interns = std::sync::Arc::new(interns);
    let mut caller_native_item = make_link("caller_native", "demo", "demo::caller_native", 7);
    caller_native_item
        .jir
        .use_shared_interns(std::sync::Arc::clone(&shared_interns));
    caller_native_item.refs.insert(fb_js_name.clone());
    let mut caller_unknown_item = make_link("caller_unknown", "demo", "demo::caller_unknown", 7);
    caller_unknown_item
        .jir
        .use_shared_interns(std::sync::Arc::clone(&shared_interns));
    caller_unknown_item.refs.insert(fb_js_name.clone());
    let fb_item = make_link(fb_name_str, "core", "core::ptr::swap_nonoverlapping", 2);

    let mut table = BTreeMap::new();
    table.insert(caller_native_name.clone(), caller_native_item);
    table.insert(caller_unknown_name.clone(), caller_unknown_item);
    table.insert(fb_js_name.clone(), fb_item);

    let mut funcs = BTreeMap::new();
    funcs.insert(caller_native_name.clone(), Ok(f_native));
    funcs.insert(caller_unknown_name.clone(), Ok(f_unknown));
    funcs.insert(
        fb_js_name.clone(),
        Ok(make_func(
            vec![],
            vec![RBlock {
                params: vec![],
                plain_ops: vec![],
                term: RTerm::Return(None),
            }],
        )),
    );

    let native_bodies = BTreeMap::new();
    let mut policy = ByteViewReachPolicy {
        table: &table,
        funcs: &funcs,
        native_bodies: &native_bodies,
        vtables: build_vtable_ref_map(&table),
    };

    let mut enqueued_native = Vec::new();
    policy.expand(&caller_native_name, &mut |n| enqueued_native.push(n));
    assert!(
        enqueued_native.is_empty(),
        "dead fallback of natively-lowered typed_swap_nonoverlapping must not be enqueued: {enqueued_native:?}"
    );

    let mut enqueued_unknown = Vec::new();
    policy.expand(&caller_unknown_name, &mut |n| enqueued_unknown.push(n));
    assert_eq!(
        enqueued_unknown,
        vec![fb_js_name],
        "unknown intrinsic fallback MUST still be enqueued fail-closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive positive and adversarial fixtures for typed custom allocators"
)]
fn typed_custom_allocator_stays_proxy_free_and_fails_closed_on_byte_hazards() {
    use mires_jir_ssa::repr::CellDef;
    use rcgjs_object::jir::origin::CallerLocation;
    use rcgjs_object::jir::semantic::CallSemantic;

    #[derive(Clone, Copy, Debug)]
    enum AllocCase {
        // Positive:
        AllocNullCheckAndSingleWideCast,
        AllocTransmuteNullCheckAndSingleWideCast,
        AllocIntrinsicTransmuteNullCheckAndSingleWideCast,
        AllocUnitPtrTransmuteNullCheckAndSingleWideCast,
        AllocControlFlowWrapperToWideCast,
        AllocViaNonNullCastToWideStruct,
        ReallocSameWideStruct,
        DeallocWideStruct,
        ScaleTransmuteZeroCheck,
        // Adversarial:
        AllocTransmuteToUsizeReturnEscape,
        AllocIntrinsicTransmuteNonZeroCmpEscape,
        AllocControlFlowReturnEscape,
        ScaleTransmuteToUsizeReturnEscape,
        DerefByteAfterWideCast,
        StoreByteBeforeWideCast,
        ByteOffsetBeforeWideCast,
        EscapeViaReturn,
        EscapeViaUserAggregate,
        MultiTypeWideCasts,
        CastToOneByteBool,
        ReallocOpaqueOldPtr,
        ReallocMismatchedType,
        AddressTakenCellEscape,
        UnknownCalleeEscape,
    }

    let run = |case: AllocCase| -> ByteViewHazard {
        let mut interns = Interns::new();
        let sym_alloc = interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
        let sym_realloc = interns.intern_str("_RNvCs1_7___rustc14___rust_realloc");
        let sym_dealloc = interns.intern_str("_RNvCs1_7___rustc14___rust_dealloc");
        let sym_nn_new = interns.intern_str("core$ptr$non_null$NonNull$new");
        let sym_nn_cast = interns.intern_str("core$ptr$non_null$NonNull$cast");
        let sym_unknown = interns.intern_str("user$mystery_sink");
        let sym_transmute = interns.intern_str("transmute_unchecked");
        let s_some = interns.intern_str("Some");
        let s_none = interns.intern_str("None");
        let s_continue = interns.intern_str("Continue");
        let s_break = interns.intern_str("Break");
        let s_nn = interns.intern_str("NonNull");
        let s_wide = interns.intern_str("WideItem");
        let s_raw_table = interns.intern_str("RawTableInner");

        let std_crate = 2u64;
        let user_crate = 77u64;
        let std_crates = BTreeSet::from([std_crate]);

        let t_u8 = TypeId(0);
        let t_u32 = TypeId(1);
        let t_f32 = TypeId(2);
        let t_u64 = TypeId(3);
        let t_bool = TypeId(4);
        let t_usize = TypeId(5);
        let t_ptr_u8 = TypeId(6);
        let t_ptr_u32 = TypeId(7);
        let t_ptr_f32 = TypeId(8);
        let t_ptr_u64 = TypeId(9);
        let t_ptr_bool = TypeId(10);
        let t_wide = TypeId(11);
        let t_ptr_wide = TypeId(12);
        let t_nn_u8 = TypeId(13);
        let t_opt_nn_u8 = TypeId(14);
        let t_nn_wide = TypeId(15);
        let t_raw_table = TypeId(16);
        let t_ptr_ptr_u8 = TypeId(17);
        let t_unit = TypeId(18);
        let t_ptr_unit = TypeId(19);
        let t_cf_nn_u8 = TypeId(20);

        interns.types.insert(make_desc(
            0,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            Some((false, 8)),
        ));
        interns.types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            Some((false, 32)),
        ));
        interns
            .types
            .insert(make_desc(2, TypeKind::Float(FloatWidth::F32), 4, None));
        interns.types.insert(make_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            8,
            Some((false, 64)),
        ));
        interns.types.insert(make_desc(4, TypeKind::Bool, 1, None));
        interns.types.insert(make_desc(
            5,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            Some((false, 32)),
        ));
        for (id, pointee) in [
            (6, t_u8),
            (7, t_u32),
            (8, t_f32),
            (9, t_u64),
            (10, t_bool),
            (12, t_wide),
            (17, t_ptr_u8),
        ] {
            interns.types.insert(make_desc(
                id,
                TypeKind::RawPointer {
                    pointee,
                    mutable: true,
                },
                4,
                None,
            ));
        }
        let mut wide_desc = make_desc(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: user_crate,
                    local_hash: 500,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: s_wide,
                    fields: vec![],
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            16,
            None,
        );
        wide_desc.js.is_indirect = true;
        interns.types.insert(wide_desc);

        let mut nn_u8_desc = make_desc(
            13,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 600,
                },
                args: vec![t_u8],
                kind: AdtKind::Struct {
                    name: s_nn,
                    fields: vec![],
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            4,
            None,
        );
        nn_u8_desc.js.peeled = t_ptr_u8;
        interns.types.insert(nn_u8_desc);

        interns.types.insert(make_desc(
            14,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 601,
                },
                args: vec![t_nn_u8],
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: vec![],
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: vec![rcgjs_object::jir::types::FieldDescriptor {
                                key: rcgjs_object::jir::types::FieldKey::Index(0),
                                ty: t_nn_u8,
                                offset: 0,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: rcgjs_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            4,
            None,
        ));

        let mut nn_wide_desc = make_desc(
            15,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 600,
                },
                args: vec![t_wide],
                kind: AdtKind::Struct {
                    name: s_nn,
                    fields: vec![],
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            4,
            None,
        );
        nn_wide_desc.js.peeled = t_ptr_wide;
        interns.types.insert(nn_wide_desc);

        let mut rt_desc = make_desc(
            16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: user_crate,
                    local_hash: 700,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: s_raw_table,
                    fields: vec![],
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            8,
            None,
        );
        rt_desc.js.is_indirect = true;
        interns.types.insert(rt_desc);

        interns
            .types
            .insert(make_desc(18, TypeKind::Tuple(vec![]), 0, None));
        interns.types.insert(make_desc(
            19,
            TypeKind::RawPointer {
                pointee: t_unit,
                mutable: false,
            },
            4,
            None,
        ));
        interns.types.insert(make_desc(
            20,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 602,
                },
                args: vec![t_unit, t_nn_u8],
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: s_continue,
                            fields: vec![rcgjs_object::jir::types::FieldDescriptor {
                                key: rcgjs_object::jir::types::FieldKey::Index(0),
                                ty: t_nn_u8,
                                offset: 0,
                            }],
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_break,
                            fields: vec![],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: rcgjs_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            4,
            None,
        ));

        let mk_item = |name: &str, crate_name: &str, dp: &str| LinkItem {
            name: JsName::new(name.to_owned()),
            kind: rcgjs_object::item::ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: rcgjs_object::item::Linkage::internal(),
            debug_path: dp.to_owned(),
            crate_name: crate_name.to_owned(),
            order: None,
            map: rcgjs_object::object::ItemMap::default(),
            dts: None,
            optimization: rcgjs_object::item::OptimizationInfo::default(),
            allocator_provider: rcgjs_object::item::AllocatorProvider::default(),
            jir: rcgjs_object::item::LinkJir::default(),
        };
        let user_item = mk_item("smallvec$try_grow", "custom_vec", "custom_vec::try_grow");
        let mut items = BTreeMap::new();
        items.insert(
            JsName::new("core$ptr$non_null$NonNull$new".to_owned()),
            mk_item(
                "core$ptr$non_null$NonNull$new",
                "core",
                "core::ptr::non_null::NonNull::<u8>::new",
            ),
        );
        items.insert(
            JsName::new("core$ptr$non_null$NonNull$cast".to_owned()),
            mk_item(
                "core$ptr$non_null$NonNull$cast",
                "core",
                "core::ptr::non_null::NonNull::<u8>::cast::<WideItem>",
            ),
        );
        items.insert(
            JsName::new("user$mystery_sink".to_owned()),
            mk_item(
                "user$mystery_sink",
                "custom_vec",
                "custom_vec::mystery_sink",
            ),
        );

        let foreign_call = |res: Option<u32>, sym, args: Vec<ValueId>| {
            op(
                res,
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 1,
                        },
                        symbol: sym,
                    },
                    args,
                    track_caller: CallerLocation::default(),
                    semantic: CallSemantic::Ordinary,
                },
            )
        };
        let direct_call = |res: Option<u32>, sym, args: Vec<ValueId>| {
            op(
                res,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: std_crate,
                                local_hash: 1,
                            },
                            instantiation: 1,
                        },
                        link_name: sym,
                    },
                    args,
                    track_caller: CallerLocation::default(),
                    semantic: CallSemantic::Ordinary,
                },
            )
        };

        let mut cells: IndexVec<CellId, CellDef> = IndexVec::new();
        let (values, params, ops, term) = match case {
            AllocCase::AllocNullCheckAndSingleWideCast => (
                vec![t_usize, t_ptr_u8, t_usize, t_usize, t_bool, t_ptr_u32],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(1),
                            from: t_ptr_u8,
                            to: t_usize,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                    ),
                    op(
                        Some(4),
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: ValueId(2),
                            r: ValueId(3),
                            ty: t_usize,
                        },
                    ),
                    op(
                        Some(5),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: t_ptr_u8,
                            to: t_ptr_u32,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(5))),
            ),
            AllocCase::AllocViaNonNullCastToWideStruct => (
                vec![t_usize, t_ptr_u8, t_opt_nn_u8, t_usize, t_nn_u8, t_nn_wide],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    direct_call(Some(2), sym_nn_new, vec![ValueId(1)]),
                    op(Some(3), OpKind::Discriminant(ValueId(2))),
                    op(
                        Some(4),
                        OpKind::Field {
                            base: ValueId(2),
                            variant: Some(1),
                            field: 0,
                        },
                    ),
                    direct_call(Some(5), sym_nn_cast, vec![ValueId(4)]),
                ],
                RTerm::Return(Some(ValueId(5))),
            ),
            AllocCase::ReallocSameWideStruct => (
                vec![
                    t_ptr_wide, t_usize, t_ptr_u8, t_ptr_u8, t_usize, t_usize, t_bool, t_ptr_wide,
                ],
                vec![ValueId(0), ValueId(1)],
                vec![
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ptr_wide,
                            to: t_ptr_u8,
                        },
                    ),
                    foreign_call(Some(3), sym_realloc, vec![ValueId(2), ValueId(1)]),
                    op(
                        Some(4),
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(3),
                            from: t_ptr_u8,
                            to: t_usize,
                        },
                    ),
                    op(
                        Some(5),
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                    ),
                    op(
                        Some(6),
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: ValueId(4),
                            r: ValueId(5),
                            ty: t_usize,
                        },
                    ),
                    op(
                        Some(7),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(3),
                            from: t_ptr_u8,
                            to: t_ptr_wide,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(7))),
            ),
            AllocCase::DeallocWideStruct => (
                vec![t_ptr_wide, t_ptr_u8],
                vec![ValueId(0)],
                vec![
                    op(
                        Some(1),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ptr_wide,
                            to: t_ptr_u8,
                        },
                    ),
                    foreign_call(None, sym_dealloc, vec![ValueId(1)]),
                ],
                RTerm::Return(None),
            ),
            AllocCase::DerefByteAfterWideCast => (
                vec![t_usize, t_ptr_u8, t_ptr_u32, t_u8],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: t_ptr_u8,
                            to: t_ptr_u32,
                        },
                    ),
                    op(Some(3), OpKind::Deref(ValueId(1))),
                ],
                RTerm::Return(Some(ValueId(3))),
            ),
            AllocCase::StoreByteBeforeWideCast => (
                vec![t_usize, t_ptr_u8, t_u8, t_ptr_u32],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    op(
                        Some(2),
                        OpKind::Const(ConstTree::Scalar { bits: 42, bytes: 1 }),
                    ),
                    op(
                        None,
                        OpKind::StoreThrough {
                            ptr: ValueId(1),
                            v: ValueId(2),
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: t_ptr_u8,
                            to: t_ptr_u32,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(3))),
            ),
            AllocCase::ByteOffsetBeforeWideCast => (
                vec![t_usize, t_ptr_u8, t_ptr_u8, t_ptr_wide],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    op(
                        Some(2),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(1),
                            r: ValueId(0),
                            ty: t_ptr_u8,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(2),
                            from: t_ptr_u8,
                            to: t_ptr_wide,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(3))),
            ),
            AllocCase::EscapeViaReturn => (
                vec![t_usize, t_ptr_u8],
                vec![ValueId(0)],
                vec![foreign_call(Some(1), sym_alloc, vec![ValueId(0)])],
                RTerm::Return(Some(ValueId(1))),
            ),
            AllocCase::EscapeViaUserAggregate => (
                vec![t_usize, t_ptr_u8, t_raw_table],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    op(
                        Some(2),
                        OpKind::Aggregate {
                            ty: t_raw_table,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(1)],
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(2))),
            ),
            AllocCase::MultiTypeWideCasts => (
                vec![t_usize, t_ptr_u8, t_ptr_u32, t_ptr_f32],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: t_ptr_u8,
                            to: t_ptr_u32,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: t_ptr_u8,
                            to: t_ptr_f32,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(2))),
            ),
            AllocCase::CastToOneByteBool => (
                vec![t_usize, t_ptr_u8, t_ptr_bool],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: t_ptr_u8,
                            to: t_ptr_bool,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(2))),
            ),
            AllocCase::ReallocOpaqueOldPtr => (
                vec![t_ptr_u8, t_usize, t_ptr_u8, t_ptr_u32],
                vec![ValueId(0), ValueId(1)],
                vec![
                    foreign_call(Some(2), sym_realloc, vec![ValueId(0), ValueId(1)]),
                    op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(2),
                            from: t_ptr_u8,
                            to: t_ptr_u32,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(3))),
            ),
            AllocCase::ReallocMismatchedType => (
                vec![t_ptr_u64, t_usize, t_ptr_u8, t_ptr_u8, t_ptr_u32],
                vec![ValueId(0), ValueId(1)],
                vec![
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ptr_u64,
                            to: t_ptr_u8,
                        },
                    ),
                    foreign_call(Some(3), sym_realloc, vec![ValueId(2), ValueId(1)]),
                    op(
                        Some(4),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(3),
                            from: t_ptr_u8,
                            to: t_ptr_u32,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(4))),
            ),
            AllocCase::AddressTakenCellEscape => {
                cells.push(CellDef {
                    ty: t_ptr_u8,
                    boxed: true,
                    origin: OriginId(0),
                });
                (
                    vec![t_usize, t_ptr_u8, t_ptr_ptr_u8, t_ptr_u32],
                    vec![ValueId(0)],
                    vec![
                        op(None, OpKind::CellAlloc(CellId(0))),
                        foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                        op(
                            None,
                            OpKind::CellStore {
                                cell: CellId(0),
                                v: ValueId(1),
                            },
                        ),
                        op(
                            Some(2),
                            OpKind::RawView {
                                root: Root::Cell(CellId(0)),
                                path: vec![],
                                mutable: true,
                            },
                        ),
                        op(
                            Some(3),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(1),
                                from: t_ptr_u8,
                                to: t_ptr_u32,
                            },
                        ),
                    ],
                    RTerm::Return(Some(ValueId(3))),
                )
            }
            AllocCase::AllocTransmuteNullCheckAndSingleWideCast => (
                vec![t_usize, t_ptr_u8, t_usize, t_usize, t_bool, t_ptr_u32],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(1),
                            from: t_ptr_u8,
                            to: t_usize,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                    ),
                    op(
                        Some(4),
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: ValueId(2),
                            r: ValueId(3),
                            ty: t_usize,
                        },
                    ),
                    op(
                        Some(5),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: t_ptr_u8,
                            to: t_ptr_u32,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(5))),
            ),
            AllocCase::AllocIntrinsicTransmuteNullCheckAndSingleWideCast => (
                vec![t_usize, t_ptr_u8, t_usize, t_usize, t_bool, t_ptr_u32],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    op(
                        Some(2),
                        OpKind::Intrinsic {
                            name: sym_transmute,
                            types: vec![t_ptr_u8, t_usize],
                            args: vec![ValueId(1)],
                            fallback: None,
                            track_caller: CallerLocation::default(),
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                    ),
                    op(
                        Some(4),
                        OpKind::Binary {
                            op: BinaryOp::Ne,
                            l: ValueId(2),
                            r: ValueId(3),
                            ty: t_usize,
                        },
                    ),
                    op(
                        Some(5),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: t_ptr_u8,
                            to: t_ptr_u32,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(5))),
            ),
            AllocCase::AllocUnitPtrTransmuteNullCheckAndSingleWideCast => (
                vec![
                    t_usize, t_ptr_u8, t_ptr_unit, t_usize, t_usize, t_bool, t_ptr_u32,
                ],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: t_ptr_u8,
                            to: t_ptr_unit,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(2),
                            from: t_ptr_unit,
                            to: t_usize,
                        },
                    ),
                    op(
                        Some(4),
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                    ),
                    op(
                        Some(5),
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: ValueId(3),
                            r: ValueId(4),
                            ty: t_usize,
                        },
                    ),
                    op(
                        Some(6),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: t_ptr_u8,
                            to: t_ptr_u32,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(6))),
            ),
            AllocCase::AllocControlFlowWrapperToWideCast => (
                vec![
                    t_usize, t_ptr_u8, t_nn_u8, t_cf_nn_u8, t_usize, t_nn_u8, t_nn_wide,
                ],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    op(
                        Some(2),
                        OpKind::Aggregate {
                            ty: t_nn_u8,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(1)],
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Aggregate {
                            ty: t_cf_nn_u8,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(2)],
                        },
                    ),
                    op(Some(4), OpKind::Discriminant(ValueId(3))),
                    op(
                        Some(5),
                        OpKind::Field {
                            base: ValueId(3),
                            variant: Some(0),
                            field: 0,
                        },
                    ),
                    direct_call(Some(6), sym_nn_cast, vec![ValueId(5)]),
                ],
                RTerm::Return(Some(ValueId(6))),
            ),
            AllocCase::ScaleTransmuteZeroCheck => (
                vec![t_ptr_wide, t_ptr_u8, t_usize, t_usize, t_bool],
                vec![ValueId(0)],
                vec![
                    op(
                        Some(1),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ptr_wide,
                            to: t_ptr_u8,
                        },
                    ),
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(1),
                            from: t_ptr_u8,
                            to: t_usize,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                    ),
                    op(
                        Some(4),
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: ValueId(2),
                            r: ValueId(3),
                            ty: t_usize,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(4))),
            ),
            AllocCase::AllocTransmuteToUsizeReturnEscape => (
                vec![t_usize, t_ptr_u8, t_usize, t_ptr_u32],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(1),
                            from: t_ptr_u8,
                            to: t_usize,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: t_ptr_u8,
                            to: t_ptr_u32,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(2))),
            ),
            AllocCase::AllocIntrinsicTransmuteNonZeroCmpEscape => (
                vec![t_usize, t_ptr_u8, t_usize, t_usize, t_bool, t_ptr_u32],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    op(
                        Some(2),
                        OpKind::Intrinsic {
                            name: sym_transmute,
                            types: vec![t_ptr_u8, t_usize],
                            args: vec![ValueId(1)],
                            fallback: None,
                            track_caller: CallerLocation::default(),
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
                    ),
                    op(
                        Some(4),
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: ValueId(2),
                            r: ValueId(3),
                            ty: t_usize,
                        },
                    ),
                    op(
                        Some(5),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: t_ptr_u8,
                            to: t_ptr_u32,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(5))),
            ),
            AllocCase::AllocControlFlowReturnEscape => (
                vec![t_usize, t_ptr_u8, t_nn_u8, t_cf_nn_u8],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    op(
                        Some(2),
                        OpKind::Aggregate {
                            ty: t_nn_u8,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(1)],
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Aggregate {
                            ty: t_cf_nn_u8,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(2)],
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(3))),
            ),
            AllocCase::ScaleTransmuteToUsizeReturnEscape => (
                vec![t_ptr_wide, t_ptr_u8, t_usize],
                vec![ValueId(0)],
                vec![
                    op(
                        Some(1),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ptr_wide,
                            to: t_ptr_u8,
                        },
                    ),
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(1),
                            from: t_ptr_u8,
                            to: t_usize,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(2))),
            ),
            AllocCase::UnknownCalleeEscape => (
                vec![t_usize, t_ptr_u8, t_ptr_u32],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    direct_call(None, sym_unknown, vec![ValueId(1)]),
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: t_ptr_u8,
                            to: t_ptr_u32,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(2))),
            ),
        };

        let mut func = make_func(
            values,
            vec![RBlock {
                params,
                plain_ops: ops,
                term,
            }],
        );
        func.cells = cells;
        analyze_func(&user_item, &func, &interns, &items, &std_crates, false)
    };

    for case in [
        AllocCase::AllocNullCheckAndSingleWideCast,
        AllocCase::AllocTransmuteNullCheckAndSingleWideCast,
        AllocCase::AllocIntrinsicTransmuteNullCheckAndSingleWideCast,
        AllocCase::AllocUnitPtrTransmuteNullCheckAndSingleWideCast,
        AllocCase::AllocControlFlowWrapperToWideCast,
        AllocCase::AllocViaNonNullCastToWideStruct,
        AllocCase::ReallocSameWideStruct,
        AllocCase::DeallocWideStruct,
        AllocCase::ScaleTransmuteZeroCheck,
    ] {
        let h = run(case);
        assert!(
            !h.raw_byte_derefs && !h.scalar_byte_views,
            "clean typed custom allocator {case:?} must stay ProxyFreeElideScalar, got {h:?}"
        );
    }

    for case in [
        AllocCase::AllocTransmuteToUsizeReturnEscape,
        AllocCase::AllocIntrinsicTransmuteNonZeroCmpEscape,
        AllocCase::AllocControlFlowReturnEscape,
        AllocCase::ScaleTransmuteToUsizeReturnEscape,
        AllocCase::DerefByteAfterWideCast,
        AllocCase::StoreByteBeforeWideCast,
        AllocCase::ByteOffsetBeforeWideCast,
        AllocCase::EscapeViaReturn,
        AllocCase::EscapeViaUserAggregate,
        AllocCase::MultiTypeWideCasts,
        AllocCase::CastToOneByteBool,
        AllocCase::ReallocOpaqueOldPtr,
        AllocCase::ReallocMismatchedType,
        AllocCase::AddressTakenCellEscape,
        AllocCase::UnknownCalleeEscape,
    ] {
        let h = run(case);
        assert!(
            h.raw_byte_derefs,
            "adversarial raw allocator case {case:?} MUST force raw_byte_derefs, got {h:?}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "positive and adversarial CastKind::Transmute fixtures for NonNull::new/cast and byte reinterpretation"
)]
fn transmute_nonnull_new_and_cast_stay_proxy_free_and_reject_reinterp() {
    use rcgjs_object::jir::origin::CallerLocation;
    use rcgjs_object::jir::semantic::CallSemantic;

    #[derive(Clone, Copy, Debug)]
    enum Case {
        // Positive (`ProxyFreeElideScalar`):
        AllocNonNullNewAndCastTransmute,
        AllocNonNullZstTransmuteNullCheckAndCast,
        ReallocNonScalarSmallVecTryGrowTransmute,
        ReallocScalarSmallVecTryGrowTransmute,
        // Adversarial (must force `raw_byte_derefs`):
        AllocTransmuteToByteArray,
        AllocTransmuteToOptionNonZeroU32,
        AllocTransmuteToOptionNonNullU32,
        AllocTransmuteToOptionNonNullU8ReturnEscape,
        AllocTransmuteNonNullU8ToNonNullI8,
        AllocTransmuteToRefWide,
        ReallocTransmuteMismatchedOldPtr,
        NonScalarScaleTransmuteToByteArray,
        NonScalarScaleTransmuteToWrongWideType,
        // Adversarial scalar-scale (must force `scalar_byte_views`):
        ScalarScaleTransmuteToWrongScalarType,
        ScalarScaleTransmuteToByteArray,
        ScalarScaleTransmuteToOptionNonZeroU32,
    }

    let run = |case: Case| -> ByteViewHazard {
        let mut interns = Interns::new();
        let sym_alloc = interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
        let sym_realloc = interns.intern_str("_RNvCs1_7___rustc14___rust_realloc");
        let s_some = interns.intern_str("Some");
        let s_none = interns.intern_str("None");
        let s_nn = interns.intern_str("NonNull");
        let s_nz = interns.intern_str("NonZero");
        let s_wide = interns.intern_str("WideItem");

        let std_crate = 2u64;
        let user_crate = 77u64;
        let std_crates = BTreeSet::from([std_crate]);

        let t_u8 = TypeId(0);
        let t_i8 = TypeId(1);
        let t_u32 = TypeId(2);
        let t_f32 = TypeId(3);
        let t_u64 = TypeId(4);
        let t_usize = TypeId(5);
        let t_bool = TypeId(6);
        let t_unit = TypeId(7);
        let t_wide = TypeId(8);
        let t_ptr_u8 = TypeId(9);
        let t_ptr_i8 = TypeId(10);
        let t_ptr_u32 = TypeId(11);
        let t_ptr_f32 = TypeId(12);
        let t_ptr_u64 = TypeId(13);
        let t_ptr_unit = TypeId(14);
        let t_ptr_wide = TypeId(15);
        let t_ref_wide = TypeId(16);
        let t_nn_u8 = TypeId(17);
        let t_nn_i8 = TypeId(18);
        let t_nn_u32 = TypeId(19);
        let t_nn_f32 = TypeId(20);
        let t_nn_u64 = TypeId(21);
        let t_nn_unit = TypeId(22);
        let t_nn_wide = TypeId(23);
        let t_opt_nn_u8 = TypeId(24);
        let t_opt_nn_u32 = TypeId(25);
        let t_nz_u32 = TypeId(26);
        let t_opt_nz_u32 = TypeId(27);
        let t_bytes4 = TypeId(28);

        interns.types.insert(make_desc(
            0,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            Some((false, 8)),
        ));
        interns.types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W8,
            },
            1,
            Some((true, 8)),
        ));
        interns.types.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            Some((false, 32)),
        ));
        interns
            .types
            .insert(make_desc(3, TypeKind::Float(FloatWidth::F32), 4, None));
        interns.types.insert(make_desc(
            4,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            8,
            Some((false, 64)),
        ));
        interns.types.insert(make_desc(
            5,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            Some((false, 32)),
        ));
        interns.types.insert(make_desc(6, TypeKind::Bool, 1, None));
        interns
            .types
            .insert(make_desc(7, TypeKind::Tuple(vec![]), 0, None));

        let mut wide_desc = make_desc(
            8,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: user_crate,
                    local_hash: 500,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: s_wide,
                    fields: vec![],
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            16,
            None,
        );
        wide_desc.js.is_indirect = true;
        interns.types.insert(wide_desc);

        for (id, pointee, mutable) in [
            (9, t_u8, true),
            (10, t_i8, true),
            (11, t_u32, true),
            (12, t_f32, true),
            (13, t_u64, true),
            (14, t_unit, false),
            (15, t_wide, true),
        ] {
            interns.types.insert(make_desc(
                id,
                TypeKind::RawPointer { pointee, mutable },
                4,
                None,
            ));
        }
        interns.types.insert(make_desc(
            16,
            TypeKind::Reference {
                pointee: t_wide,
                mutable: false,
            },
            4,
            None,
        ));

        for (id, elem, peeled_ptr) in [
            (17, t_u8, t_ptr_u8),
            (18, t_i8, t_ptr_i8),
            (19, t_u32, t_ptr_u32),
            (20, t_f32, t_ptr_f32),
            (21, t_u64, t_ptr_u64),
            (22, t_unit, t_ptr_unit),
            (23, t_wide, t_ptr_wide),
        ] {
            let mut nn = make_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: std_crate,
                        local_hash: 600,
                    },
                    args: vec![elem],
                    kind: AdtKind::Struct {
                        name: s_nn,
                        fields: vec![],
                    },
                    meta: rcgjs_object::jir::types::AdtMeta::default(),
                },
                4,
                None,
            );
            nn.js.peeled = peeled_ptr;
            interns.types.insert(nn);
        }

        let mk_option = |id: u128, inner: TypeId| {
            make_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: std_crate,
                        local_hash: 601,
                    },
                    args: vec![inner],
                    kind: AdtKind::Enum {
                        variants: vec![
                            VariantDescriptor {
                                name: s_none,
                                fields: vec![],
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: s_some,
                                fields: vec![rcgjs_object::jir::types::FieldDescriptor {
                                    key: rcgjs_object::jir::types::FieldKey::Index(0),
                                    ty: inner,
                                    offset: 0,
                                }],
                                logical_discr: 1,
                            },
                        ],
                        tag_layout: rcgjs_object::jir::types::EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                    },
                    meta: rcgjs_object::jir::types::AdtMeta::default(),
                },
                4,
                None,
            )
        };
        interns.types.insert(mk_option(24, t_nn_u8));
        interns.types.insert(mk_option(25, t_nn_u32));

        let mut nz = make_desc(
            26,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 605,
                },
                args: vec![t_u32],
                kind: AdtKind::Struct {
                    name: s_nz,
                    fields: vec![],
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            4,
            None,
        );
        nz.js.peeled = t_u32;
        interns.types.insert(nz);
        interns.types.insert(mk_option(27, t_nz_u32));
        interns.types.insert(make_desc(
            28,
            TypeKind::Array {
                element: t_u8,
                length: 4,
            },
            4,
            None,
        ));

        let user_item = LinkItem {
            name: JsName::new("smallvec$try_grow".to_owned()),
            kind: rcgjs_object::item::ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: rcgjs_object::item::Linkage::internal(),
            debug_path: "smallvec::SmallVec::<A>::try_grow".to_owned(),
            crate_name: "smallvec".to_owned(),
            order: None,
            map: rcgjs_object::object::ItemMap::default(),
            dts: None,
            optimization: rcgjs_object::item::OptimizationInfo::default(),
            allocator_provider: rcgjs_object::item::AllocatorProvider::default(),
            jir: rcgjs_object::item::LinkJir::default(),
        };
        let items = BTreeMap::new();
        let foreign_call = |res: Option<u32>, sym, args: Vec<ValueId>| {
            op(
                res,
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 1,
                        },
                        symbol: sym,
                    },
                    args,
                    track_caller: CallerLocation::default(),
                    semantic: CallSemantic::Ordinary,
                },
            )
        };
        let transmute_op = |res: u32, v: u32, from: TypeId, to: TypeId| {
            op(
                Some(res),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(v),
                    from,
                    to,
                },
            )
        };

        let (values, params, ops, term) = match case {
            Case::AllocNonNullNewAndCastTransmute => (
                vec![t_usize, t_ptr_u8, t_opt_nn_u8, t_usize, t_nn_u8, t_nn_wide],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    transmute_op(2, 1, t_ptr_u8, t_opt_nn_u8),
                    op(Some(3), OpKind::Discriminant(ValueId(2))),
                    op(
                        Some(4),
                        OpKind::Field {
                            base: ValueId(2),
                            variant: Some(1),
                            field: 0,
                        },
                    ),
                    transmute_op(5, 4, t_nn_u8, t_nn_wide),
                ],
                RTerm::Return(Some(ValueId(5))),
            ),
            Case::AllocNonNullZstTransmuteNullCheckAndCast => (
                vec![
                    t_usize, t_ptr_u8, t_nn_unit, t_ptr_unit, t_usize, t_usize, t_bool, t_nn_wide,
                ],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    transmute_op(2, 1, t_ptr_u8, t_nn_unit),
                    transmute_op(3, 2, t_nn_unit, t_ptr_unit),
                    transmute_op(4, 3, t_ptr_unit, t_usize),
                    op(
                        Some(5),
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                    ),
                    op(
                        Some(6),
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: ValueId(4),
                            r: ValueId(5),
                            ty: t_usize,
                        },
                    ),
                    transmute_op(7, 1, t_ptr_u8, t_nn_wide),
                ],
                RTerm::Return(Some(ValueId(7))),
            ),
            Case::ReallocNonScalarSmallVecTryGrowTransmute => (
                vec![
                    t_nn_wide,
                    t_usize,
                    t_nn_u8,
                    t_ptr_u8,
                    t_ptr_u8,
                    t_opt_nn_u8,
                    t_usize,
                    t_nn_u8,
                    t_nn_wide,
                ],
                vec![ValueId(0), ValueId(1)],
                vec![
                    transmute_op(2, 0, t_nn_wide, t_nn_u8),
                    transmute_op(3, 2, t_nn_u8, t_ptr_u8),
                    foreign_call(Some(4), sym_realloc, vec![ValueId(3), ValueId(1)]),
                    transmute_op(5, 4, t_ptr_u8, t_opt_nn_u8),
                    op(Some(6), OpKind::Discriminant(ValueId(5))),
                    op(
                        Some(7),
                        OpKind::Field {
                            base: ValueId(5),
                            variant: Some(1),
                            field: 0,
                        },
                    ),
                    transmute_op(8, 7, t_nn_u8, t_nn_wide),
                ],
                RTerm::Return(Some(ValueId(8))),
            ),
            Case::ReallocScalarSmallVecTryGrowTransmute => (
                vec![
                    t_nn_u32,
                    t_usize,
                    t_nn_u8,
                    t_ptr_u8,
                    t_ptr_u8,
                    t_opt_nn_u8,
                    t_usize,
                    t_nn_u8,
                    t_nn_u32,
                ],
                vec![ValueId(0), ValueId(1)],
                vec![
                    transmute_op(2, 0, t_nn_u32, t_nn_u8),
                    transmute_op(3, 2, t_nn_u8, t_ptr_u8),
                    foreign_call(Some(4), sym_realloc, vec![ValueId(3), ValueId(1)]),
                    transmute_op(5, 4, t_ptr_u8, t_opt_nn_u8),
                    op(Some(6), OpKind::Discriminant(ValueId(5))),
                    op(
                        Some(7),
                        OpKind::Field {
                            base: ValueId(5),
                            variant: Some(1),
                            field: 0,
                        },
                    ),
                    transmute_op(8, 7, t_nn_u8, t_nn_u32),
                ],
                RTerm::Return(Some(ValueId(8))),
            ),
            Case::AllocTransmuteToByteArray => (
                vec![t_usize, t_ptr_u8, t_bytes4],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    transmute_op(2, 1, t_ptr_u8, t_bytes4),
                ],
                RTerm::Return(Some(ValueId(2))),
            ),
            Case::AllocTransmuteToOptionNonZeroU32 => (
                vec![t_usize, t_ptr_u8, t_opt_nz_u32, t_nz_u32],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    transmute_op(2, 1, t_ptr_u8, t_opt_nz_u32),
                    op(
                        Some(3),
                        OpKind::Field {
                            base: ValueId(2),
                            variant: Some(1),
                            field: 0,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(3))),
            ),
            Case::AllocTransmuteToOptionNonNullU32 => (
                vec![t_usize, t_ptr_u8, t_opt_nn_u32],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    transmute_op(2, 1, t_ptr_u8, t_opt_nn_u32),
                ],
                RTerm::Return(Some(ValueId(2))),
            ),
            Case::AllocTransmuteToOptionNonNullU8ReturnEscape => (
                vec![t_usize, t_ptr_u8, t_opt_nn_u8],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    transmute_op(2, 1, t_ptr_u8, t_opt_nn_u8),
                ],
                RTerm::Return(Some(ValueId(2))),
            ),
            Case::AllocTransmuteNonNullU8ToNonNullI8 => (
                vec![t_usize, t_ptr_u8, t_nn_u8, t_nn_i8],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    transmute_op(2, 1, t_ptr_u8, t_nn_u8),
                    transmute_op(3, 2, t_nn_u8, t_nn_i8),
                ],
                RTerm::Return(Some(ValueId(3))),
            ),
            Case::AllocTransmuteToRefWide => (
                vec![t_usize, t_ptr_u8, t_ref_wide],
                vec![ValueId(0)],
                vec![
                    foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                    transmute_op(2, 1, t_ptr_u8, t_ref_wide),
                ],
                RTerm::Return(Some(ValueId(2))),
            ),
            Case::ReallocTransmuteMismatchedOldPtr => (
                vec![
                    t_nn_u64,
                    t_usize,
                    t_nn_u8,
                    t_ptr_u8,
                    t_ptr_u8,
                    t_opt_nn_u8,
                    t_nn_u8,
                    t_nn_u32,
                ],
                vec![ValueId(0), ValueId(1)],
                vec![
                    transmute_op(2, 0, t_nn_u64, t_nn_u8),
                    transmute_op(3, 2, t_nn_u8, t_ptr_u8),
                    foreign_call(Some(4), sym_realloc, vec![ValueId(3), ValueId(1)]),
                    transmute_op(5, 4, t_ptr_u8, t_opt_nn_u8),
                    op(
                        Some(6),
                        OpKind::Field {
                            base: ValueId(5),
                            variant: Some(1),
                            field: 0,
                        },
                    ),
                    transmute_op(7, 6, t_nn_u8, t_nn_u32),
                ],
                RTerm::Return(Some(ValueId(7))),
            ),
            Case::NonScalarScaleTransmuteToByteArray => (
                vec![t_nn_wide, t_nn_u8, t_bytes4],
                vec![ValueId(0)],
                vec![
                    transmute_op(1, 0, t_nn_wide, t_nn_u8),
                    transmute_op(2, 1, t_nn_u8, t_bytes4),
                ],
                RTerm::Return(Some(ValueId(2))),
            ),
            Case::NonScalarScaleTransmuteToWrongWideType => (
                vec![t_nn_wide, t_nn_u8, t_nn_u32],
                vec![ValueId(0)],
                vec![
                    transmute_op(1, 0, t_nn_wide, t_nn_u8),
                    transmute_op(2, 1, t_nn_u8, t_nn_u32),
                ],
                RTerm::Return(Some(ValueId(2))),
            ),
            Case::ScalarScaleTransmuteToWrongScalarType => (
                vec![t_nn_u32, t_nn_u8, t_nn_f32],
                vec![ValueId(0)],
                vec![
                    transmute_op(1, 0, t_nn_u32, t_nn_u8),
                    transmute_op(2, 1, t_nn_u8, t_nn_f32),
                ],
                RTerm::Return(Some(ValueId(2))),
            ),
            Case::ScalarScaleTransmuteToByteArray => (
                vec![t_nn_u32, t_nn_u8, t_bytes4],
                vec![ValueId(0)],
                vec![
                    transmute_op(1, 0, t_nn_u32, t_nn_u8),
                    transmute_op(2, 1, t_nn_u8, t_bytes4),
                ],
                RTerm::Return(Some(ValueId(2))),
            ),
            Case::ScalarScaleTransmuteToOptionNonZeroU32 => (
                vec![t_nn_u32, t_nn_u8, t_opt_nz_u32, t_nz_u32],
                vec![ValueId(0)],
                vec![
                    transmute_op(1, 0, t_nn_u32, t_nn_u8),
                    transmute_op(2, 1, t_nn_u8, t_opt_nz_u32),
                    op(
                        Some(3),
                        OpKind::Field {
                            base: ValueId(2),
                            variant: Some(1),
                            field: 0,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(3))),
            ),
        };

        let func = make_func(
            values,
            vec![RBlock {
                params,
                plain_ops: ops,
                term,
            }],
        );
        analyze_func(&user_item, &func, &interns, &items, &std_crates, false)
    };

    for case in [
        Case::AllocNonNullNewAndCastTransmute,
        Case::AllocNonNullZstTransmuteNullCheckAndCast,
        Case::ReallocNonScalarSmallVecTryGrowTransmute,
        Case::ReallocScalarSmallVecTryGrowTransmute,
    ] {
        let h = run(case);
        assert!(
            !h.raw_byte_derefs && !h.scalar_byte_views,
            "clean NonNull::new/cast transmute case {case:?} must stay ProxyFreeElideScalar, got {h:?}"
        );
    }

    for case in [
        Case::AllocTransmuteToByteArray,
        Case::AllocTransmuteToOptionNonZeroU32,
        Case::AllocTransmuteToOptionNonNullU32,
        Case::AllocTransmuteToOptionNonNullU8ReturnEscape,
        Case::AllocTransmuteNonNullU8ToNonNullI8,
        Case::AllocTransmuteToRefWide,
        Case::ReallocTransmuteMismatchedOldPtr,
        Case::NonScalarScaleTransmuteToByteArray,
        Case::NonScalarScaleTransmuteToWrongWideType,
    ] {
        let h = run(case);
        assert!(
            h.raw_byte_derefs,
            "adversarial transmute case {case:?} MUST force raw_byte_derefs, got {h:?}"
        );
    }

    for case in [
        Case::ScalarScaleTransmuteToWrongScalarType,
        Case::ScalarScaleTransmuteToByteArray,
        Case::ScalarScaleTransmuteToOptionNonZeroU32,
    ] {
        let h = run(case);
        assert!(
            h.scalar_byte_views,
            "adversarial scalar-scale transmute case {case:?} MUST force scalar_byte_views, got {h:?}"
        );
    }
}
