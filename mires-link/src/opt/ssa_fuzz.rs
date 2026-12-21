//! Deterministic, seed-driven JIR-R SSA random function generator and differential optimizer
//! fuzzer.
//!
//! Generates well-typed, verifier-clean JIR-R [`Func`]s spanning diamonds, counted/nested loops,
//! multi-way `SwitchInt` + enum discriminant threading, raw-pointer slice iterators, aliasing vs.
//! non-aliasing stack cells and pointers, checked arithmetic, and bounds-check asserts. Every
//! generated function is validated through:
//! 1. Input and output [`Func::verify_with_interns`].
//! 2. Full SSA pipeline (`opt::pipeline::optimize_verified_with_facts_and_effects`) with strict
//!    zero witness failures.
//! 3. `mires_interp::compare_funcs` differential semantic evaluation over edge and random inputs.
//! 4. Dynamic shadow witness verification (`opt::dynamic_witness::ScopedDynamicWitness`).
//! 5. Randomized pass-subset ablation (`PassConfig` and direct per-pass sequences).
//! 6. JS lowering (`lower::lower_func`) + JS-AST verification (`lower::js::verify_ast::verify_decl`).
//!
//! Scale seed count via `MIRES_SSA_FUZZ_SEEDS=<N>` (default: 120).

use std::collections::BTreeMap;
use std::num::NonZeroU64;

use mires_interp::{compare_funcs, Heap, Hooks, Trap, Value};
use mires_object::index_vec::IndexVec;
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AbiSignature, BinaryOp, Body, BodySemantic, CastKind, ConstTree, DefinitionId, FnBody,
    InlineHint, ItemId, Signature, TypeId, UnaryOp,
};
use mires_object::jir::types::{
    AdtKind, AdtMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts,
    LayoutFacts, PointerForm, TypeDescriptor, TypeKind, VariantDescriptor, WireEnumRepr,
};

use crate::item::JsName;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    BlockTarget, CellId, Func, FuncBuilder, OpKind, PreAbi, Proj, RAssertMessage, RBlockId, RTerm,
    Root, SwitchCase, ValueId,
};
use crate::jir::summary::ItemSummary;
use crate::jsast;
use crate::lower::js::verify_ast::{verify_decl, VerifyConfig};
use crate::lower::{lower_func, LowerInput, LoweringPhase, NestedClone, StrWireRepr};
use crate::opt::dce;
use crate::opt::dynamic_witness::{ScopedDynamicWitness, WitnessPass};
use crate::opt::gvn;
use crate::opt::licm;
use crate::opt::partial_escape::{self, SinkPureMode};
use crate::opt::pipeline::{optimize_verified_with_facts_and_effects, OptStats};
use crate::opt::range;
use crate::opt::slice_forward;
use crate::opt::slice_iter;
use crate::opt::witness::{self, AnchoredWitness, WitnessBatch};
use crate::opts::{OptimizerConfig, OptimizerPassMask, Opts, Profile};

// ---------------------------------------------------------------------------
// Deterministic PRNG & Seed Configuration
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    fn next_u64(&mut self) -> u64 {
        let mut z = self.0;
        self.0 = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn usize_range(&mut self, max_exclusive: usize) -> usize {
        if max_exclusive <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % max_exclusive
    }

    fn u32_range(&mut self, max_exclusive: u32) -> u32 {
        if max_exclusive <= 1 {
            return 0;
        }
        (self.next_u64() as u32) % max_exclusive
    }

    fn chance(&mut self, num: u32, den: u32) -> bool {
        self.u32_range(den) < num
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.usize_range(items.len())]
    }
}

fn configured_seeds(default_count: u64) -> u64 {
    crate::env::read_test_var("MIRES_SSA_FUZZ_SEEDS")
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default_count)
}

// ---------------------------------------------------------------------------
// Shared TypeTable & Interns Fixture
// ---------------------------------------------------------------------------

const UNIT: TypeId = TypeId(1);
const BOOL: TypeId = TypeId(2);
const U8: TypeId = TypeId(3);
const I32: TypeId = TypeId(4);
const U32: TypeId = TypeId(5);
const I64: TypeId = TypeId(6);
const U64: TypeId = TypeId(7);
const I32_BOOL: TypeId = TypeId(8);
const U32_BOOL: TypeId = TypeId(9);
const I64_BOOL: TypeId = TypeId(10);
const PAIR: TypeId = TypeId(11);
const TRIPLE: TypeId = TypeId(12);
const TUP_I32_U32: TypeId = TypeId(13);
const MAYBE_I32: TypeId = TypeId(14);
const ARR_U32_4: TypeId = TypeId(15);
const SLICE_U32: TypeId = TypeId(16);
const REF_SLICE_U32: TypeId = TypeId(17);
const REF_I32: TypeId = TypeId(18);
const MUT_REF_I32: TypeId = TypeId(19);
const REF_U32: TypeId = TypeId(20);
const MUT_REF_U32: TypeId = TypeId(21);
const REF_I64: TypeId = TypeId(22);
const MUT_REF_I64: TypeId = TypeId(23);
const REF_PAIR: TypeId = TypeId(24);
const MUT_REF_PAIR: TypeId = TypeId(25);
const REF_ARR_U32_4: TypeId = TypeId(26);
const MUT_REF_ARR_U32_4: TypeId = TypeId(27);
const RAW_CONST_U32: TypeId = TypeId(28);
const STR_TY: TypeId = TypeId(29);
const REF_STR: TypeId = TypeId(30);

const O: OriginId = OriginId(0);

fn def_id(n: u64) -> DefinitionId {
    DefinitionId {
        crate_id: 99,
        local_hash: n,
    }
}

fn item_id(n: u64) -> ItemId {
    ItemId {
        definition: def_id(n),
        instantiation: u128::from(n),
    }
}

fn base_desc(id: TypeId, kind: TypeKind, size: u64) -> TypeDescriptor {
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::sized(
            size,
            NonZeroU64::new(size.clamp(1, 8)).expect("invariant: clamped align is non-zero"),
        ),
        js: JsFacts {
            int: None,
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
        },
    }
}

fn int_desc(id: TypeId, signed: bool, width: IntWidth) -> TypeDescriptor {
    let size = u64::from(width.bits() / 8);
    let mut d = base_desc(id, TypeKind::Integer { signed, width }, size);
    d.js.int = Some(IntFacts { signed, width });
    d.js.byte_element = !signed && width == IntWidth::W8;
    d
}

fn ref_desc(id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm) -> TypeDescriptor {
    let mut d = base_desc(id, TypeKind::Reference { pointee, mutable }, 4);
    d.js.pointer_form = Some(form);
    d
}

fn raw_desc(id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm) -> TypeDescriptor {
    let mut d = base_desc(id, TypeKind::RawPointer { pointee, mutable }, 4);
    d.js.pointer_form = Some(form);
    d
}

fn tuple_desc(id: TypeId, elems: Vec<(TypeId, u64)>, size: u64) -> TypeDescriptor {
    let elem_tys: Vec<TypeId> = elems.iter().map(|&(t, _)| t).collect();
    let fields: Vec<FieldDescriptor> = elems
        .into_iter()
        .enumerate()
        .map(|(idx, (ty, offset))| FieldDescriptor {
            ty,
            offset,
            key: FieldKey::Index(idx as u32),
        })
        .collect();
    let mut d = base_desc(id, TypeKind::Tuple(elem_tys), size);
    d.js.is_indirect = !fields.is_empty();
    d.js.needs_clone = !fields.is_empty();
    d.js.fields = fields;
    d
}

fn build_fuzz_interns() -> Interns {
    let mut interns = Interns::new();
    interns.intern_str("js_abort");
    interns.intern_str(WitnessPass::Bce.default_message());
    interns.intern_str(WitnessPass::Gvn.default_message());
    interns.intern_str(WitnessPass::Licm.default_message());

    let pair_name = interns.intern_str("Pair");
    let triple_name = interns.intern_str("Triple");
    let maybe_name = interns.intern_str("MaybeI32");
    let fa = interns.intern_str("a");
    let fb = interns.intern_str("b");
    let fx = interns.intern_str("x");
    let fy = interns.intern_str("y");
    let fflag = interns.intern_str("flag");
    let v_none = interns.intern_str("None");
    let v_some = interns.intern_str("Some");

    let mut unit = base_desc(UNIT, TypeKind::Tuple(Vec::new()), 0);
    unit.layout = LayoutFacts::zst();
    interns.intern_type(unit);
    interns.intern_type(base_desc(BOOL, TypeKind::Bool, 1));
    interns.intern_type(int_desc(U8, false, IntWidth::W8));
    interns.intern_type(int_desc(I32, true, IntWidth::W32));
    interns.intern_type(int_desc(U32, false, IntWidth::W32));
    interns.intern_type(int_desc(I64, true, IntWidth::W64));
    interns.intern_type(int_desc(U64, false, IntWidth::W64));

    interns.intern_type(tuple_desc(I32_BOOL, vec![(I32, 0), (BOOL, 4)], 8));
    interns.intern_type(tuple_desc(U32_BOOL, vec![(U32, 0), (BOOL, 4)], 8));
    interns.intern_type(tuple_desc(I64_BOOL, vec![(I64, 0), (BOOL, 8)], 16));
    interns.intern_type(tuple_desc(TUP_I32_U32, vec![(I32, 0), (U32, 4)], 8));

    let pair_fields = vec![
        FieldDescriptor {
            ty: I32,
            offset: 0,
            key: FieldKey::Name(fa),
        },
        FieldDescriptor {
            ty: U32,
            offset: 4,
            key: FieldKey::Name(fb),
        },
    ];
    let mut pair = base_desc(
        PAIR,
        TypeKind::Adt {
            def: def_id(200),
            args: Vec::new(),
            kind: AdtKind::Struct {
                name: pair_name,
                fields: pair_fields.clone(),
            },
            meta: AdtMeta::default(),
        },
        8,
    );
    pair.name = Some(pair_name);
    pair.js.is_indirect = true;
    pair.js.needs_clone = true;
    pair.js.fields = pair_fields;
    interns.intern_type(pair);

    let triple_fields = vec![
        FieldDescriptor {
            ty: I32,
            offset: 0,
            key: FieldKey::Name(fx),
        },
        FieldDescriptor {
            ty: I64,
            offset: 8,
            key: FieldKey::Name(fy),
        },
        FieldDescriptor {
            ty: BOOL,
            offset: 16,
            key: FieldKey::Name(fflag),
        },
    ];
    let mut triple = base_desc(
        TRIPLE,
        TypeKind::Adt {
            def: def_id(201),
            args: Vec::new(),
            kind: AdtKind::Struct {
                name: triple_name,
                fields: triple_fields.clone(),
            },
            meta: AdtMeta::default(),
        },
        24,
    );
    triple.name = Some(triple_name);
    triple.js.is_indirect = true;
    triple.js.needs_clone = true;
    triple.js.fields = triple_fields;
    interns.intern_type(triple);

    let mut maybe = base_desc(
        MAYBE_I32,
        TypeKind::Adt {
            def: def_id(202),
            args: Vec::new(),
            kind: AdtKind::Enum {
                variants: vec![
                    VariantDescriptor {
                        name: v_none,
                        fields: Vec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: v_some,
                        fields: vec![FieldDescriptor {
                            ty: I32,
                            offset: 4,
                            key: FieldKey::Index(0),
                        }],
                        logical_discr: 1,
                    },
                ],
                tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                result_ok_variant: None,
                tag_key: None,
            },
            meta: AdtMeta::default(),
        },
        8,
    );
    maybe.name = Some(maybe_name);
    maybe.js.is_indirect = true;
    maybe.js.needs_clone = true;
    maybe.js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(maybe);

    let mut arr = base_desc(
        ARR_U32_4,
        TypeKind::Array {
            element: U32,
            length: 4,
        },
        16,
    );
    arr.js.is_indirect = true;
    arr.js.needs_clone = true;
    arr.js.fields = vec![FieldDescriptor {
        ty: U32,
        offset: 0,
        key: FieldKey::Index(0),
    }];
    interns.intern_type(arr);

    let mut slice = base_desc(SLICE_U32, TypeKind::Slice(U32), 0);
    slice.layout = LayoutFacts::unknown(false);
    slice.js.is_indirect = true;
    interns.intern_type(slice);
    interns.intern_type(ref_desc(
        REF_SLICE_U32,
        SLICE_U32,
        false,
        PointerForm::FatSlice,
    ));

    interns.intern_type(ref_desc(REF_I32, I32, false, PointerForm::Slot));
    interns.intern_type(ref_desc(MUT_REF_I32, I32, true, PointerForm::Slot));
    interns.intern_type(ref_desc(REF_U32, U32, false, PointerForm::Slot));
    interns.intern_type(ref_desc(MUT_REF_U32, U32, true, PointerForm::Slot));
    interns.intern_type(ref_desc(REF_I64, I64, false, PointerForm::Slot));
    interns.intern_type(ref_desc(MUT_REF_I64, I64, true, PointerForm::Slot));
    interns.intern_type(ref_desc(REF_PAIR, PAIR, false, PointerForm::Thin));
    interns.intern_type(ref_desc(MUT_REF_PAIR, PAIR, true, PointerForm::Thin));
    interns.intern_type(ref_desc(REF_ARR_U32_4, ARR_U32_4, false, PointerForm::Thin));
    interns.intern_type(ref_desc(
        MUT_REF_ARR_U32_4,
        ARR_U32_4,
        true,
        PointerForm::Thin,
    ));
    interns.intern_type(raw_desc(RAW_CONST_U32, U32, false, PointerForm::Slot));

    let mut str_ty = base_desc(STR_TY, TypeKind::Str, 0);
    str_ty.layout = LayoutFacts::unknown(false);
    str_ty.js.is_indirect = true;
    interns.intern_type(str_ty);
    interns.intern_type(ref_desc(REF_STR, STR_TY, false, PointerForm::Str));

    interns
}

fn make_sig(arguments: Vec<TypeId>, result: TypeId) -> Signature {
    Signature {
        abi: AbiSignature {
            parameters: arguments.len() as u16,
            spread: None,
            caller_location: false,
            inline: InlineHint::None,
        },
        arguments,
        result,
    }
}

// ---------------------------------------------------------------------------
// SSA Value Pools & Low-Level Emission Helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Default)]
struct ValEnv {
    by_ty: BTreeMap<TypeId, Vec<ValueId>>,
}

impl ValEnv {
    fn push(&mut self, ty: TypeId, v: ValueId) {
        self.by_ty.entry(ty).or_default().push(v);
    }

    fn pick(&self, ty: TypeId, rng: &mut Rng) -> Option<ValueId> {
        self.by_ty
            .get(&ty)
            .filter(|list| !list.is_empty())
            .map(|list| *rng.pick(list))
    }

    fn get_or_const(
        &mut self,
        b: &mut FuncBuilder,
        bb: RBlockId,
        ty: TypeId,
        rng: &mut Rng,
    ) -> ValueId {
        if let Some(v) = self.pick(ty, rng) {
            if rng.chance(4, 5) {
                return v;
            }
        }
        let c = emit_rand_const(b, bb, ty, rng);
        self.push(ty, c);
        c
    }
}

fn c_bool(b: &mut FuncBuilder, bb: RBlockId, val: bool) -> ValueId {
    b.op(
        bb,
        OpKind::Const(ConstTree::Scalar {
            bits: u128::from(val),
            bytes: 1,
        }),
        BOOL,
        O,
    )
}

fn c_u8(b: &mut FuncBuilder, bb: RBlockId, val: u8) -> ValueId {
    b.op(
        bb,
        OpKind::Const(ConstTree::Scalar {
            bits: u128::from(val),
            bytes: 1,
        }),
        U8,
        O,
    )
}

fn c_i32(b: &mut FuncBuilder, bb: RBlockId, val: i32) -> ValueId {
    b.op(
        bb,
        OpKind::Const(ConstTree::Scalar {
            bits: u128::from(val as u32),
            bytes: 4,
        }),
        I32,
        O,
    )
}

fn c_u32(b: &mut FuncBuilder, bb: RBlockId, val: u32) -> ValueId {
    b.op(
        bb,
        OpKind::Const(ConstTree::Scalar {
            bits: u128::from(val),
            bytes: 4,
        }),
        U32,
        O,
    )
}

fn c_i64(b: &mut FuncBuilder, bb: RBlockId, val: i64) -> ValueId {
    b.op(
        bb,
        OpKind::Const(ConstTree::Scalar {
            bits: u128::from(val as u64),
            bytes: 8,
        }),
        I64,
        O,
    )
}

fn c_u64(b: &mut FuncBuilder, bb: RBlockId, val: u64) -> ValueId {
    b.op(
        bb,
        OpKind::Const(ConstTree::Scalar {
            bits: u128::from(val),
            bytes: 8,
        }),
        U64,
        O,
    )
}

fn emit_rand_const(b: &mut FuncBuilder, bb: RBlockId, ty: TypeId, rng: &mut Rng) -> ValueId {
    match ty {
        BOOL => c_bool(b, bb, rng.chance(1, 2)),
        U8 => {
            const POOL: [u8; 6] = [0, 1, 7, 127, 128, 255];
            c_u8(b, bb, *rng.pick(&POOL))
        }
        I32 => {
            const POOL: [i32; 9] = [0, 1, -1, 3, -7, 15, 255, i32::MIN, i32::MAX];
            c_i32(b, bb, *rng.pick(&POOL))
        }
        U32 => {
            const POOL: [u32; 9] = [0, 1, 2, 3, 4, 7, 16, 0x8000_0000, u32::MAX];
            c_u32(b, bb, *rng.pick(&POOL))
        }
        I64 => {
            const POOL: [i64; 8] = [0, 1, -1, 13, -42, 0x1_0000_0001, i64::MIN, i64::MAX];
            c_i64(b, bb, *rng.pick(&POOL))
        }
        U64 => {
            const POOL: [u64; 8] = [
                0,
                1,
                5,
                31,
                0x1_0000_0001,
                0x7fff_ffff,
                u64::MAX,
                0x5a5a_5a5a,
            ];
            c_u64(b, bb, *rng.pick(&POOL))
        }
        _ => c_i32(b, bb, 0),
    }
}

fn bin(
    b: &mut FuncBuilder,
    bb: RBlockId,
    op: BinaryOp,
    l: ValueId,
    r: ValueId,
    op_ty: TypeId,
    res_ty: TypeId,
) -> ValueId {
    b.op(
        bb,
        OpKind::Binary {
            op,
            l,
            r,
            ty: op_ty,
        },
        res_ty,
        O,
    )
}

fn int_cast(b: &mut FuncBuilder, bb: RBlockId, v: ValueId, from: TypeId, to: TypeId) -> ValueId {
    if from == to {
        return v;
    }
    b.op(
        bb,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v,
            from,
            to,
        },
        to,
        O,
    )
}

fn make_pair(b: &mut FuncBuilder, bb: RBlockId, a: ValueId, bv: ValueId) -> ValueId {
    b.op(
        bb,
        OpKind::Aggregate {
            ty: PAIR,
            variant: 0,
            active_field: None,
            fields: vec![a, bv],
        },
        PAIR,
        O,
    )
}

fn make_triple(
    b: &mut FuncBuilder,
    bb: RBlockId,
    x: ValueId,
    y: ValueId,
    flag: ValueId,
) -> ValueId {
    b.op(
        bb,
        OpKind::Aggregate {
            ty: TRIPLE,
            variant: 0,
            active_field: None,
            fields: vec![x, y, flag],
        },
        TRIPLE,
        O,
    )
}

fn make_tup(b: &mut FuncBuilder, bb: RBlockId, a: ValueId, bv: ValueId) -> ValueId {
    b.op(
        bb,
        OpKind::Aggregate {
            ty: TUP_I32_U32,
            variant: 0,
            active_field: None,
            fields: vec![a, bv],
        },
        TUP_I32_U32,
        O,
    )
}

fn make_maybe_none(b: &mut FuncBuilder, bb: RBlockId) -> ValueId {
    b.op(
        bb,
        OpKind::Aggregate {
            ty: MAYBE_I32,
            variant: 0,
            active_field: None,
            fields: Vec::new(),
        },
        MAYBE_I32,
        O,
    )
}

fn make_maybe_some(b: &mut FuncBuilder, bb: RBlockId, val: ValueId) -> ValueId {
    b.op(
        bb,
        OpKind::Aggregate {
            ty: MAYBE_I32,
            variant: 1,
            active_field: None,
            fields: vec![val],
        },
        MAYBE_I32,
        O,
    )
}

fn make_arr4(b: &mut FuncBuilder, bb: RBlockId, elems: [ValueId; 4]) -> ValueId {
    b.op(
        bb,
        OpKind::Aggregate {
            ty: ARR_U32_4,
            variant: 0,
            active_field: None,
            fields: elems.to_vec(),
        },
        ARR_U32_4,
        O,
    )
}

fn assert_bounds(b: &mut FuncBuilder, bb: RBlockId, index: ValueId, length: ValueId) {
    let cond = bin(b, bb, BinaryOp::Lt, index, length, U32, BOOL);
    b.effect(
        bb,
        OpKind::Assert {
            cond,
            expected: true,
            msg: RAssertMessage::BoundsCheck { length, index },
            track_caller: CallerLocation::None,
        },
        O,
    );
}

const INT_TYS: [TypeId; 4] = [I32, U32, I64, U64];

fn emit_random_scalar_op(
    b: &mut FuncBuilder,
    bb: RBlockId,
    env: &mut ValEnv,
    rng: &mut Rng,
    roll: u32,
    allow_trapping_asserts: bool,
) {
    const PURE_BINS: [BinaryOp; 6] = [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::BitAnd,
        BinaryOp::BitOr,
        BinaryOp::BitXor,
    ];
    const CMPS: [BinaryOp; 6] = [
        BinaryOp::Eq,
        BinaryOp::Ne,
        BinaryOp::Lt,
        BinaryOp::Le,
        BinaryOp::Gt,
        BinaryOp::Ge,
    ];
    match roll {
        0..=3 => {
            let ty = *rng.pick(&INT_TYS);
            let l = env.get_or_const(b, bb, ty, rng);
            let r = env.get_or_const(b, bb, ty, rng);
            let op = *rng.pick(&PURE_BINS);
            let v1 = bin(b, bb, op, l, r, ty, ty);
            env.push(ty, v1);
            if rng.chance(1, 3) {
                let is_comm = matches!(
                    op,
                    BinaryOp::Add
                        | BinaryOp::Mul
                        | BinaryOp::BitAnd
                        | BinaryOp::BitOr
                        | BinaryOp::BitXor
                );
                let (l2, r2) = if is_comm && rng.chance(1, 2) {
                    (r, l)
                } else {
                    (l, r)
                };
                let v2 = bin(b, bb, op, l2, r2, ty, ty);
                env.push(ty, v2);
            }
        }
        4 => {
            let ty = *rng.pick(&INT_TYS);
            let l = env.get_or_const(b, bb, ty, rng);
            let sh = env.get_or_const(b, bb, U32, rng);
            let op = if rng.chance(1, 2) {
                BinaryOp::Shl
            } else {
                BinaryOp::Shr
            };
            let v = bin(b, bb, op, l, sh, ty, ty);
            env.push(ty, v);
        }
        5 => {
            let signed = rng.chance(1, 2);
            let op = if rng.chance(1, 2) {
                BinaryOp::Div
            } else {
                BinaryOp::Rem
            };
            if signed {
                let l = env.get_or_const(b, bb, I32, rng);
                let r_raw = env.get_or_const(b, bb, I32, rng);
                let mask = c_i32(b, bb, 0x7fff);
                let one = c_i32(b, bb, 1);
                let r_masked = bin(b, bb, BinaryOp::BitAnd, r_raw, mask, I32, I32);
                let denom = bin(b, bb, BinaryOp::BitOr, r_masked, one, I32, I32);
                let v = bin(b, bb, op, l, denom, I32, I32);
                env.push(I32, v);
            } else {
                let l = env.get_or_const(b, bb, U32, rng);
                let r_raw = env.get_or_const(b, bb, U32, rng);
                let one = c_u32(b, bb, 1);
                let denom = bin(b, bb, BinaryOp::BitOr, r_raw, one, U32, U32);
                let v = bin(b, bb, op, l, denom, U32, U32);
                env.push(U32, v);
            }
        }
        6 => {
            let (ty, pair_ty) = if rng.chance(1, 2) {
                (I32, I32_BOOL)
            } else {
                (U32, U32_BOOL)
            };
            let l = env.get_or_const(b, bb, ty, rng);
            let r = env.get_or_const(b, bb, ty, rng);
            let op = *rng.pick(&[
                BinaryOp::AddWithOverflow,
                BinaryOp::SubWithOverflow,
                BinaryOp::MulWithOverflow,
            ]);
            let pair = bin(b, bb, op, l, r, ty, pair_ty);
            let val = b.op(
                bb,
                OpKind::Field {
                    base: pair,
                    variant: None,
                    field: 0,
                },
                ty,
                O,
            );
            let ovf = b.op(
                bb,
                OpKind::Field {
                    base: pair,
                    variant: None,
                    field: 1,
                },
                BOOL,
                O,
            );
            env.push(ty, val);
            env.push(BOOL, ovf);
            if allow_trapping_asserts && rng.chance(1, 5) {
                let msg_op = match op {
                    BinaryOp::AddWithOverflow => BinaryOp::Add,
                    BinaryOp::SubWithOverflow => BinaryOp::Sub,
                    _ => BinaryOp::Mul,
                };
                b.effect(
                    bb,
                    OpKind::Assert {
                        cond: ovf,
                        expected: false,
                        msg: RAssertMessage::Overflow {
                            op: msg_op,
                            left: l,
                            right: r,
                        },
                        track_caller: CallerLocation::None,
                    },
                    O,
                );
            }
        }
        7 => {
            if rng.chance(2, 3) {
                let ty = *rng.pick(&INT_TYS);
                let l = env.get_or_const(b, bb, ty, rng);
                let r = env.get_or_const(b, bb, ty, rng);
                let cmp = *rng.pick(&CMPS);
                let bv = bin(b, bb, cmp, l, r, ty, BOOL);
                env.push(BOOL, bv);
            } else if rng.chance(1, 2) {
                let bv = env.get_or_const(b, bb, BOOL, rng);
                let nb = b.op(
                    bb,
                    OpKind::Unary {
                        op: UnaryOp::Not,
                        v: bv,
                        ty: BOOL,
                    },
                    BOOL,
                    O,
                );
                env.push(BOOL, nb);
            } else {
                let iv = env.get_or_const(b, bb, I32, rng);
                let neg = b.op(
                    bb,
                    OpKind::Unary {
                        op: UnaryOp::Neg,
                        v: iv,
                        ty: I32,
                    },
                    I32,
                    O,
                );
                env.push(I32, neg);
            }
        }
        _ => {
            const CAST_SRCS: [TypeId; 6] = [BOOL, U8, I32, U32, I64, U64];
            const CAST_DSTS: [TypeId; 5] = [U8, I32, U32, I64, U64];
            let from = *rng.pick(&CAST_SRCS);
            let to = *rng.pick(&CAST_DSTS);
            let src = env.get_or_const(b, bb, from, rng);
            let dst = int_cast(b, bb, src, from, to);
            env.push(to, dst);
        }
    }
}

fn emit_random_agg_or_mem_op(
    b: &mut FuncBuilder,
    bb: RBlockId,
    env: &mut ValEnv,
    cells: &FuzzCells,
    rng: &mut Rng,
    roll: u32,
) {
    match roll {
        9 => {
            let a = env.get_or_const(b, bb, I32, rng);
            let bv = env.get_or_const(b, bb, U32, rng);
            match rng.u32_range(3) {
                0 => {
                    let p = make_pair(b, bb, a, bv);
                    let p_use = if rng.chance(1, 2) {
                        b.op(bb, OpKind::Copy(p), PAIR, O)
                    } else {
                        b.op(bb, OpKind::Move(p), PAIR, O)
                    };
                    let f0 = b.op(
                        bb,
                        OpKind::Field {
                            base: p_use,
                            variant: None,
                            field: 0,
                        },
                        I32,
                        O,
                    );
                    let f1 = b.op(
                        bb,
                        OpKind::Field {
                            base: p_use,
                            variant: None,
                            field: 1,
                        },
                        U32,
                        O,
                    );
                    env.push(I32, f0);
                    env.push(U32, f1);
                }
                1 => {
                    let c = env.get_or_const(b, bb, I64, rng);
                    let fl = env.get_or_const(b, bb, BOOL, rng);
                    let tr = make_triple(b, bb, a, c, fl);
                    let tr_c = b.op(bb, OpKind::Copy(tr), TRIPLE, O);
                    let fx = b.op(
                        bb,
                        OpKind::Field {
                            base: tr_c,
                            variant: None,
                            field: 0,
                        },
                        I32,
                        O,
                    );
                    let fy = b.op(
                        bb,
                        OpKind::Field {
                            base: tr_c,
                            variant: None,
                            field: 1,
                        },
                        I64,
                        O,
                    );
                    env.push(I32, fx);
                    env.push(I64, fy);
                }
                _ => {
                    let t = make_tup(b, bb, a, bv);
                    let t_use = if rng.chance(1, 2) {
                        b.op(bb, OpKind::Copy(t), TUP_I32_U32, O)
                    } else {
                        b.op(bb, OpKind::Move(t), TUP_I32_U32, O)
                    };
                    let t0 = b.op(
                        bb,
                        OpKind::Field {
                            base: t_use,
                            variant: None,
                            field: 0,
                        },
                        I32,
                        O,
                    );
                    let t1 = b.op(
                        bb,
                        OpKind::Field {
                            base: t_use,
                            variant: None,
                            field: 1,
                        },
                        U32,
                        O,
                    );
                    env.push(I32, t0);
                    env.push(U32, t1);
                }
            }
        }
        10..=11 => {
            if let Some(ci) = cells.i32_cell {
                let v1 = b.op(bb, OpKind::CellLoad(ci), I32, O);
                env.push(I32, v1);
                if rng.chance(1, 2) {
                    let ptr = b.op(
                        bb,
                        OpKind::BorrowView {
                            root: Root::Cell(ci),
                            path: Vec::new(),
                            mutable: true,
                        },
                        MUT_REF_I32,
                        O,
                    );
                    let nv = env.get_or_const(b, bb, I32, rng);
                    b.effect(bb, OpKind::StoreThrough { ptr, v: nv }, O);
                    let v2 = b.op(bb, OpKind::CellLoad(ci), I32, O);
                    env.push(I32, v2);
                } else if let Some(cu) = cells.u32_cell {
                    let nu = env.get_or_const(b, bb, U32, rng);
                    b.effect(bb, OpKind::CellStore { cell: cu, v: nu }, O);
                    let v2 = b.op(bb, OpKind::CellLoad(ci), I32, O);
                    env.push(I32, v2);
                }
            }
        }
        12 => {
            if let Some(cp) = cells.pair_cell {
                let pa = b.op(
                    bb,
                    OpKind::BorrowView {
                        root: Root::Cell(cp),
                        path: vec![Proj::Field { field: 0, ty: I32 }],
                        mutable: true,
                    },
                    MUT_REF_I32,
                    O,
                );
                let pb = b.op(
                    bb,
                    OpKind::BorrowView {
                        root: Root::Cell(cp),
                        path: vec![Proj::Field { field: 1, ty: U32 }],
                        mutable: true,
                    },
                    MUT_REF_U32,
                    O,
                );
                let a1 = b.op(bb, OpKind::Deref(pa), I32, O);
                let nu = env.get_or_const(b, bb, U32, rng);
                b.effect(bb, OpKind::StoreThrough { ptr: pb, v: nu }, O);
                let a2 = b.op(bb, OpKind::Deref(pa), I32, O);
                let b1 = b.op(bb, OpKind::Deref(pb), U32, O);
                env.push(I32, a1);
                env.push(I32, a2);
                env.push(U32, b1);
            }
        }
        13..=14 => {
            if let Some(ca) = cells.arr_cell {
                let raw_idx = env.get_or_const(b, bb, U32, rng);
                let three = c_u32(b, bb, 3);
                let four = c_u32(b, bb, 4);
                let idx = bin(b, bb, BinaryOp::BitAnd, raw_idx, three, U32, U32);
                assert_bounds(b, bb, idx, four);
                let elem_ptr = b.op(
                    bb,
                    OpKind::BorrowView {
                        root: Root::Cell(ca),
                        path: vec![Proj::Index(idx)],
                        mutable: true,
                    },
                    MUT_REF_U32,
                    O,
                );
                let cur = b.op(bb, OpKind::Deref(elem_ptr), U32, O);
                env.push(U32, cur);
                if rng.chance(1, 2) {
                    let nv = env.get_or_const(b, bb, U32, rng);
                    b.effect(
                        bb,
                        OpKind::StoreThrough {
                            ptr: elem_ptr,
                            v: nv,
                        },
                        O,
                    );
                }
            }
        }
        _ => {
            let ty = *rng.pick(&INT_TYS);
            let l = env.get_or_const(b, bb, ty, rng);
            let r = env.get_or_const(b, bb, ty, rng);
            let tmp = bin(b, bb, BinaryOp::BitXor, l, r, ty, ty);
            let moved = if rng.chance(1, 2) {
                b.op(bb, OpKind::Move(tmp), ty, O)
            } else {
                b.op(bb, OpKind::Copy(tmp), ty, O)
            };
            env.push(ty, moved);
        }
    }
}

/// Emits a batch of randomized well-typed pure/memory/aggregate SSA ops inside `bb`.
/// Never emits UB (guarded div/rem, masked array indices, initialized cells, valid move lifetimes).
fn emit_random_ops(
    b: &mut FuncBuilder,
    bb: RBlockId,
    env: &mut ValEnv,
    cells: &FuzzCells,
    rng: &mut Rng,
    count: usize,
    allow_trapping_asserts: bool,
) {
    for _ in 0..count {
        let roll = rng.u32_range(16);
        if roll <= 8 {
            emit_random_scalar_op(b, bb, env, rng, roll, allow_trapping_asserts);
        } else {
            emit_random_agg_or_mem_op(b, bb, env, cells, rng, roll);
        }
    }
}

#[derive(Clone, Copy, Default)]
struct FuzzCells {
    i32_cell: Option<CellId>,
    u32_cell: Option<CellId>,
    pair_cell: Option<CellId>,
    arr_cell: Option<CellId>,
}

fn alloc_init_cells(
    b: &mut FuncBuilder,
    bb: RBlockId,
    init_i32: ValueId,
    init_u32: ValueId,
    rng: &mut Rng,
) -> FuzzCells {
    let i32_cell = b.cell(I32, true, O);
    let u32_cell = b.cell(U32, rng.chance(1, 2), O);
    let pair_cell = b.cell(PAIR, false, O);
    let arr_cell = b.cell(ARR_U32_4, false, O);

    b.effect(bb, OpKind::CellAlloc(i32_cell), O);
    b.effect(
        bb,
        OpKind::CellStore {
            cell: i32_cell,
            v: init_i32,
        },
        O,
    );

    b.effect(bb, OpKind::CellAlloc(u32_cell), O);
    b.effect(
        bb,
        OpKind::CellStore {
            cell: u32_cell,
            v: init_u32,
        },
        O,
    );

    let p0 = make_pair(b, bb, init_i32, init_u32);
    b.effect(bb, OpKind::CellAlloc(pair_cell), O);
    b.effect(
        bb,
        OpKind::CellStore {
            cell: pair_cell,
            v: p0,
        },
        O,
    );

    let c1 = c_u32(b, bb, 1);
    let c2 = c_u32(b, bb, 2);
    let e1 = bin(b, bb, BinaryOp::Add, init_u32, c1, U32, U32);
    let e2 = bin(b, bb, BinaryOp::BitXor, init_u32, c2, U32, U32);
    let e3 = bin(b, bb, BinaryOp::Sub, init_u32, c1, U32, U32);
    let arr0 = make_arr4(b, bb, [init_u32, e1, e2, e3]);
    b.effect(bb, OpKind::CellAlloc(arr_cell), O);
    b.effect(
        bb,
        OpKind::CellStore {
            cell: arr_cell,
            v: arr0,
        },
        O,
    );

    FuzzCells {
        i32_cell: Some(i32_cell),
        u32_cell: Some(u32_cell),
        pair_cell: Some(pair_cell),
        arr_cell: Some(arr_cell),
    }
}

fn mix_into_i64(
    b: &mut FuncBuilder,
    bb: RBlockId,
    acc: ValueId,
    val: ValueId,
    ty: TypeId,
) -> ValueId {
    let wide = int_cast(b, bb, val, ty, I64);
    let mul = c_i64(b, bb, 31);
    let shifted = bin(b, bb, BinaryOp::Mul, acc, mul, I64, I64);
    bin(b, bb, BinaryOp::BitXor, shifted, wide, I64, I64)
}

fn fold_cells_i64(
    b: &mut FuncBuilder,
    bb: RBlockId,
    mut acc: ValueId,
    cells: &FuzzCells,
) -> ValueId {
    if let Some(ci) = cells.i32_cell {
        let v = b.op(bb, OpKind::CellLoad(ci), I32, O);
        acc = mix_into_i64(b, bb, acc, v, I32);
    }
    if let Some(cu) = cells.u32_cell {
        let v = b.op(bb, OpKind::CellLoad(cu), U32, O);
        acc = mix_into_i64(b, bb, acc, v, U32);
    }
    if let Some(cp) = cells.pair_cell {
        let p = b.op(bb, OpKind::CellLoad(cp), PAIR, O);
        let fa = b.op(
            bb,
            OpKind::Field {
                base: p,
                variant: None,
                field: 0,
            },
            I32,
            O,
        );
        let fb = b.op(
            bb,
            OpKind::Field {
                base: p,
                variant: None,
                field: 1,
            },
            U32,
            O,
        );
        acc = mix_into_i64(b, bb, acc, fa, I32);
        acc = mix_into_i64(b, bb, acc, fb, U32);
    }
    if let Some(ca) = cells.arr_cell {
        for idx in 0..4u32 {
            let idx_v = c_u32(b, bb, idx);
            let el_ptr = b.op(
                bb,
                OpKind::BorrowView {
                    root: Root::Cell(ca),
                    path: vec![Proj::Index(idx_v)],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let el = b.op(bb, OpKind::Deref(el_ptr), U32, O);
            acc = mix_into_i64(b, bb, acc, el, U32);
        }
    }
    acc
}

// ---------------------------------------------------------------------------
// Input Case Construction for Each Archetype Signature
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum FuzzSig {
    /// `(i32, u32, i64, u64, bool) -> i64`
    Scalars5,
    /// `(u32, i32, u32, &[u32]) -> u64`
    LoopAndSlice,
    /// `(u32, i32, i32, u64) -> i64`
    SwitchAndEnum,
    /// `(&[u32], u32, i32) -> u64`
    SliceIter,
    /// `(i32, u32, i32, bool) -> i64`
    AliasStress,
    /// `(u32, u32, i32, i32) -> i64`
    NestedLoops,
}

fn vi32(v: i32) -> Value {
    Value::from_int(u128::from(v as u32), IntWidth::W32, true)
}

fn vu32(v: u32) -> Value {
    Value::from_int(u128::from(v), IntWidth::W32, false)
}

fn vi64(v: i64) -> Value {
    Value::from_int(u128::from(v as u64), IntWidth::W64, true)
}

fn vu64(v: u64) -> Value {
    Value::from_int(u128::from(v), IntWidth::W64, false)
}

fn alloc_u32_slice(heap: &mut Heap, elems: &[u32]) -> Value {
    let arr = Value::Aggregate {
        ty: ARR_U32_4,
        variant: 0,
        fields: elems.iter().copied().map(vu32).collect(),
    };
    let hid = heap.alloc(arr);
    Value::Slice {
        buf: mires_interp::Location::root(hid),
        off: 0,
        len: elems.len() as u64,
    }
}

fn build_input_cases(sig: FuzzSig, seed: u64) -> Vec<mires_interp::InputCase> {
    let mut rng = Rng::new(seed ^ 0x517c_c1b7_2722_0a95);
    let mut cases: Vec<mires_interp::InputCase> = Vec::new();
    match sig {
        FuzzSig::Scalars5 => {
            let fixed = [
                (0, 0, 0, 0, false),
                (1, 1, 1, 1, true),
                (-1, u32::MAX, -1, u64::MAX, true),
                (
                    i32::MIN,
                    0x8000_0000,
                    i64::MIN,
                    0x8000_0000_0000_0000,
                    false,
                ),
                (i32::MAX, 42, i64::MAX, 123456789, true),
                (-7, 3, 999, 7, false),
            ];
            for (a, b, c, d, f) in fixed {
                cases.push(Box::new(move |_| {
                    vec![vi32(a), vu32(b), vi64(c), vu64(d), Value::Bool(f)]
                }));
            }
            for _ in 0..4 {
                let a = rng.next_u64() as i32;
                let b = rng.next_u64() as u32;
                let c = rng.next_u64() as i64;
                let d = rng.next_u64();
                let f = rng.chance(1, 2);
                cases.push(Box::new(move |_| {
                    vec![vi32(a), vu32(b), vi64(c), vu64(d), Value::Bool(f)]
                }));
            }
        }
        FuzzSig::LoopAndSlice => {
            let fixed: [(u32, i32, u32, Vec<u32>); 6] = [
                (0, 0, 0, vec![]),
                (1, -1, 1, vec![7]),
                (4, 17, 3, vec![10, 20, 30, 40]),
                (7, i32::MIN, u32::MAX, vec![0, 1, 2, 3, 4, 5]),
                (3, i32::MAX, 2, vec![u32::MAX, 0, 99]),
                (5, -42, 150, vec![5, 10, 15, 20]),
            ];
            for (n, x, y, sl) in fixed {
                cases.push(Box::new(move |heap| {
                    let sv = alloc_u32_slice(heap, &sl);
                    vec![vu32(n), vi32(x), vu32(y), sv]
                }));
            }
            for _ in 0..4 {
                let n = rng.u32_range(16);
                let x = rng.next_u64() as i32;
                let y = rng.u32_range(200);
                let len = rng.usize_range(7);
                let sl: Vec<u32> = (0..len).map(|_| rng.next_u64() as u32).collect();
                cases.push(Box::new(move |heap| {
                    let sv = alloc_u32_slice(heap, &sl);
                    vec![vu32(n), vi32(x), vu32(y), sv]
                }));
            }
        }
        FuzzSig::SwitchAndEnum => {
            let fixed = [
                (0, 0, 0, 0),
                (1, 1, -1, 1),
                (2, i32::MIN, i32::MAX, u64::MAX),
                (3, -5, 13, 0x1234_5678_9abc_def0),
                (4, 42, -42, 77),
                (7, u32::MAX as i32, 0, 999),
            ];
            for (t, a, b, c) in fixed {
                cases.push(Box::new(move |_| vec![vu32(t), vi32(a), vi32(b), vu64(c)]));
            }
            for _ in 0..4 {
                let t = rng.u32_range(16);
                let a = rng.next_u64() as i32;
                let b = rng.next_u64() as i32;
                let c = rng.next_u64();
                cases.push(Box::new(move |_| vec![vu32(t), vi32(a), vi32(b), vu64(c)]));
            }
        }
        FuzzSig::SliceIter => {
            let fixed: [(Vec<u32>, u32, i32); 6] = [
                (vec![], 0, 0),
                (vec![1], 1, -1),
                (vec![10, 20, 30, 40], 3, 7),
                (vec![u32::MAX, 0, 1, 0x8000_0000, 99], 5, i32::MIN),
                (vec![3, 1, 4, 1, 5, 9, 2], 0, i32::MAX),
                (vec![42, 42], u32::MAX, -100),
            ];
            for (sl, k, bias) in fixed {
                cases.push(Box::new(move |heap| {
                    let sv = alloc_u32_slice(heap, &sl);
                    vec![sv, vu32(k), vi32(bias)]
                }));
            }
            for _ in 0..4 {
                let len = rng.usize_range(8);
                let sl: Vec<u32> = (0..len).map(|_| rng.next_u64() as u32).collect();
                let k = rng.next_u64() as u32;
                let bias = rng.next_u64() as i32;
                cases.push(Box::new(move |heap| {
                    let sv = alloc_u32_slice(heap, &sl);
                    vec![sv, vu32(k), vi32(bias)]
                }));
            }
        }
        FuzzSig::AliasStress => {
            let fixed = [
                (0, 0, 0, false),
                (0, 0, 1, true),
                (1, 1, -1, false),
                (2, 3, i32::MIN, true),
                (3, 3, i32::MAX, false),
                (-1, u32::MAX, 42, true),
            ];
            for (a, b, c, sel) in fixed {
                cases.push(Box::new(move |_| {
                    vec![vi32(a), vu32(b), vi32(c), Value::Bool(sel)]
                }));
            }
            for _ in 0..4 {
                let a = rng.next_u64() as i32;
                let b = rng.next_u64() as u32;
                let c = rng.next_u64() as i32;
                let sel = rng.chance(1, 2);
                cases.push(Box::new(move |_| {
                    vec![vi32(a), vu32(b), vi32(c), Value::Bool(sel)]
                }));
            }
        }
        FuzzSig::NestedLoops => {
            let fixed = [
                (0, 0, 0, 0),
                (1, 1, 1, 1),
                (3, 3, -1, -1),
                (2, 3, i32::MAX, 5),
                (3, 2, i32::MIN, 0),
                (7, 5, 100, -7),
            ];
            for (o, i, x, d) in fixed {
                cases.push(Box::new(move |_| vec![vu32(o), vu32(i), vi32(x), vi32(d)]));
            }
            for _ in 0..4 {
                let o = rng.u32_range(8);
                let i = rng.u32_range(8);
                let x = rng.next_u64() as i32;
                let d = (rng.next_u64() as i32) % 9;
                cases.push(Box::new(move |_| vec![vu32(o), vu32(i), vi32(x), vi32(d)]));
            }
        }
    }
    cases
}

// ---------------------------------------------------------------------------
// 7 Seed-Driven SSA Function Archetype Generators
// ---------------------------------------------------------------------------

struct GeneratedCase {
    func: Func,
    sig: FuzzSig,
    archetype: &'static str,
}

fn generate_func(seed: u64) -> GeneratedCase {
    let mut rng = Rng::new(seed);
    match seed % 7 {
        0 => GeneratedCase {
            func: gen_diamond_and_cells(seed, &mut rng),
            sig: FuzzSig::Scalars5,
            archetype: "diamond_cells",
        },
        1 => GeneratedCase {
            func: gen_counted_loop_licm_range(seed, &mut rng),
            sig: FuzzSig::LoopAndSlice,
            archetype: "counted_loop_licm_range",
        },
        2 => GeneratedCase {
            func: gen_switch_and_enum_threading(seed, &mut rng),
            sig: FuzzSig::SwitchAndEnum,
            archetype: "switch_enum_threading",
        },
        3 => GeneratedCase {
            func: gen_slice_iter_loop(seed, &mut rng),
            sig: FuzzSig::SliceIter,
            archetype: "slice_iter_loop",
        },
        4 => GeneratedCase {
            func: gen_aliasing_and_copy_elision(seed, &mut rng),
            sig: FuzzSig::AliasStress,
            archetype: "aliasing_copy_elision",
        },
        5 => GeneratedCase {
            func: gen_nested_loops_and_traps(seed, &mut rng),
            sig: FuzzSig::NestedLoops,
            archetype: "nested_loops_traps",
        },
        _ => GeneratedCase {
            func: gen_random_multiblock_dag(seed, &mut rng),
            sig: FuzzSig::Scalars5,
            archetype: "random_multiblock_dag",
        },
    }
}

/// Archetype 0: Chained/nested diamonds with aliasing & non-aliasing cells, PEA aggregates,
/// checked arithmetic, and optional early return.
fn gen_diamond_and_cells(seed: u64, rng: &mut Rng) -> Func {
    let mut b = FuncBuilder::new(item_id(seed), make_sig(vec![I32, U32, I64, U64, BOOL], I64));
    let entry = FuncBuilder::ENTRY;
    let a = b.param(I32, O);
    let bv = b.param(U32, O);
    let c = b.param(I64, O);
    let d = b.param(U64, O);
    let flag = b.param(BOOL, O);

    let cells = alloc_init_cells(&mut b, entry, a, bv, rng);
    let mut env = ValEnv::default();
    env.push(I32, a);
    env.push(U32, bv);
    env.push(I64, c);
    env.push(U64, d);
    env.push(BOOL, flag);

    let n_entry = 5 + rng.usize_range(5);
    emit_random_ops(&mut b, entry, &mut env, &cells, rng, n_entry, false);

    let mut cur_bb = entry;
    let mut cur_env = env;
    let num_diamonds = 1 + rng.usize_range(3);
    for _ in 0..num_diamonds {
        let then_bb = b.block();
        let else_bb = b.block();
        let merge_bb = b.block();

        let cond = cur_env.get_or_const(&mut b, cur_bb, BOOL, rng);
        b.terminate(
            cur_bb,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, then_bb)],
                default: BlockTarget::bare(else_bb),
            },
        );

        let mut then_env = cur_env.clone();
        let mut else_env = cur_env.clone();
        let n_then = 3 + rng.usize_range(4);
        let n_else = 3 + rng.usize_range(4);
        emit_random_ops(&mut b, then_bb, &mut then_env, &cells, rng, n_then, true);
        emit_random_ops(&mut b, else_bb, &mut else_env, &cells, rng, n_else, false);

        let m_i32 = b.block_param(merge_bb, I32, O);
        let m_u32 = b.block_param(merge_bb, U32, O);
        let m_i64 = b.block_param(merge_bb, I64, O);
        let m_pair = b.block_param(merge_bb, PAIR, O);

        if rng.chance(1, 3) {
            let early = then_env.get_or_const(&mut b, then_bb, I64, rng);
            let early = fold_cells_i64(&mut b, then_bb, early, &cells);
            b.terminate(then_bb, RTerm::Return(Some(early)));
        } else {
            let ti = then_env.get_or_const(&mut b, then_bb, I32, rng);
            let tu = then_env.get_or_const(&mut b, then_bb, U32, rng);
            let t64 = then_env.get_or_const(&mut b, then_bb, I64, rng);
            let tp = make_pair(&mut b, then_bb, ti, tu);
            b.terminate(
                then_bb,
                RTerm::Goto(BlockTarget::new(merge_bb, vec![ti, tu, t64, tp])),
            );
        }

        let ei = else_env.get_or_const(&mut b, else_bb, I32, rng);
        let eu = else_env.get_or_const(&mut b, else_bb, U32, rng);
        let e64 = else_env.get_or_const(&mut b, else_bb, I64, rng);
        let ep = make_pair(&mut b, else_bb, ei, eu);
        b.terminate(
            else_bb,
            RTerm::Goto(BlockTarget::new(merge_bb, vec![ei, eu, e64, ep])),
        );

        let pf0 = b.op(
            merge_bb,
            OpKind::Field {
                base: m_pair,
                variant: None,
                field: 0,
            },
            I32,
            O,
        );
        let pf1 = b.op(
            merge_bb,
            OpKind::Field {
                base: m_pair,
                variant: None,
                field: 1,
            },
            U32,
            O,
        );
        cur_env.push(I32, m_i32);
        cur_env.push(I32, pf0);
        cur_env.push(U32, m_u32);
        cur_env.push(U32, pf1);
        cur_env.push(I64, m_i64);
        cur_bb = merge_bb;
    }

    let acc0 = cur_env.get_or_const(&mut b, cur_bb, I64, rng);
    let fin_i32 = cur_env.get_or_const(&mut b, cur_bb, I32, rng);
    let acc1 = mix_into_i64(&mut b, cur_bb, acc0, fin_i32, I32);
    let fin_u32 = cur_env.get_or_const(&mut b, cur_bb, U32, rng);
    let acc2 = mix_into_i64(&mut b, cur_bb, acc1, fin_u32, U32);
    let final_val = fold_cells_i64(&mut b, cur_bb, acc2, &cells);
    b.terminate(cur_bb, RTerm::Return(Some(final_val)));
    b.finish()
}

/// Archetype 1: Counted loop stressing LICM (loop-invariant pure & read-only cell ops),
/// Range/BCE (masked array bounds + slice `iv < len` bounds + live trapping guard), GVN, and PEA.
fn gen_counted_loop_licm_range(seed: u64, rng: &mut Rng) -> Func {
    let mut b = FuncBuilder::new(
        item_id(seed),
        make_sig(vec![U32, I32, U32, REF_SLICE_U32], U64),
    );
    let entry = FuncBuilder::ENTRY;
    let n_raw = b.param(U32, O);
    let x = b.param(I32, O);
    let y = b.param(U32, O);
    let slice = b.param(REF_SLICE_U32, O);

    let cells = alloc_init_cells(&mut b, entry, x, y, rng);
    // Dedicated read-only invariant cell (LICM hoist target) and mutable loop cell
    let inv_cell = b.cell(I32, true, O);
    b.effect(entry, OpKind::CellAlloc(inv_cell), O);
    b.effect(
        entry,
        OpKind::CellStore {
            cell: inv_cell,
            v: x,
        },
        O,
    );
    let inv_ref = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Cell(inv_cell),
            path: Vec::new(),
            mutable: false,
        },
        REF_I32,
        O,
    );

    let seven = c_u32(&mut b, entry, 7);
    let limit = bin(&mut b, entry, BinaryOp::BitAnd, n_raw, seven, U32, U32);
    let zero_u32 = c_u32(&mut b, entry, 0);
    let zero_u64 = c_u64(&mut b, entry, 0);
    let init_pair = make_pair(&mut b, entry, x, y);

    let header = b.block();
    let body = b.block();
    let sl_read_bb = b.block();
    let sl_skip_bb = b.block();
    let latch = b.block();
    let exit = b.block();

    b.terminate(
        entry,
        RTerm::Goto(BlockTarget::new(
            header,
            vec![zero_u32, zero_u64, init_pair],
        )),
    );

    let iv = b.block_param(header, U32, O);
    let acc = b.block_param(header, U64, O);
    let lpair = b.block_param(header, PAIR, O);

    let sl_len_h = b.op(
        header,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: slice,
            ty: REF_SLICE_U32,
        },
        U32,
        O,
    );
    let cond = bin(&mut b, header, BinaryOp::Lt, iv, limit, U32, BOOL);
    b.terminate(
        header,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(1, body)],
            default: BlockTarget::bare(exit),
        },
    );

    // Body: loop-invariant computations (LICM targets!) + masked array BCE + GVN duplicates
    let c13 = c_i32(&mut b, body, 13);
    let inv_calc = bin(&mut b, body, BinaryOp::Add, x, c13, I32, I32);
    let inv_calc_dup = bin(&mut b, body, BinaryOp::Add, c13, x, I32, I32);
    let inv_load = b.op(body, OpKind::Deref(inv_ref), I32, O);
    let inv_mix = bin(
        &mut b,
        body,
        BinaryOp::BitXor,
        inv_calc,
        inv_calc_dup,
        I32,
        I32,
    );
    let inv_mix2 = bin(&mut b, body, BinaryOp::Add, inv_mix, inv_load, I32, I32);

    // Provably in-bounds array access via mask (`iv & 3 < 4`)
    let three = c_u32(&mut b, body, 3);
    let four = c_u32(&mut b, body, 4);
    let arr_idx = bin(&mut b, body, BinaryOp::BitAnd, iv, three, U32, U32);
    assert_bounds(&mut b, body, arr_idx, four);
    let arr_ptr = b.op(
        body,
        OpKind::BorrowView {
            root: Root::Cell(cells.arr_cell.expect("invariant: arr_cell exists")),
            path: vec![Proj::Index(arr_idx)],
            mutable: false,
        },
        REF_U32,
        O,
    );
    let arr_val = b.op(body, OpKind::Deref(arr_ptr), U32, O);

    // Optional live (non-redundant) bounds assert on unbounded parameter `y` on some seeds
    if rng.chance(1, 5) {
        let bound_120 = c_u32(&mut b, body, 120);
        assert_bounds(&mut b, body, y, bound_120);
    }

    let p_a = b.op(
        body,
        OpKind::Field {
            base: lpair,
            variant: None,
            field: 0,
        },
        I32,
        O,
    );
    let p_b = b.op(
        body,
        OpKind::Field {
            base: lpair,
            variant: None,
            field: 1,
        },
        U32,
        O,
    );
    let next_pa = bin(&mut b, body, BinaryOp::Add, p_a, inv_mix2, I32, I32);
    let next_pb = bin(&mut b, body, BinaryOp::BitXor, p_b, arr_val, U32, U32);

    // Guarded slice access (`iv < slice.len()`) -> Range BCE eliminates the assert inside `sl_read_bb`
    let in_slice = bin(&mut b, body, BinaryOp::Lt, iv, sl_len_h, U32, BOOL);
    b.terminate(
        body,
        RTerm::Switch {
            scrut: in_slice,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(1, sl_read_bb)],
            default: BlockTarget::bare(sl_skip_bb),
        },
    );

    let sl_len_b = b.op(
        sl_read_bb,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: slice,
            ty: REF_SLICE_U32,
        },
        U32,
        O,
    );
    assert_bounds(&mut b, sl_read_bb, iv, sl_len_b);
    let elem_ptr = b.op(
        sl_read_bb,
        OpKind::BorrowView {
            root: Root::Value(slice),
            path: vec![Proj::Deref, Proj::Index(iv)],
            mutable: false,
        },
        REF_U32,
        O,
    );
    let sl_elem = b.op(sl_read_bb, OpKind::Deref(elem_ptr), U32, O);
    let sl_elem_u64 = int_cast(&mut b, sl_read_bb, sl_elem, U32, U64);
    b.terminate(
        sl_read_bb,
        RTerm::Goto(BlockTarget::new(latch, vec![sl_elem_u64])),
    );

    let fallback = int_cast(&mut b, sl_skip_bb, arr_val, U32, U64);
    b.terminate(
        sl_skip_bb,
        RTerm::Goto(BlockTarget::new(latch, vec![fallback])),
    );

    let picked_u64 = b.block_param(latch, U64, O);
    let mut latch_env = ValEnv::default();
    latch_env.push(U32, iv);
    latch_env.push(I32, next_pa);
    latch_env.push(U32, next_pb);
    latch_env.push(U64, acc);
    latch_env.push(U64, picked_u64);
    let n_latch = 2 + rng.usize_range(3);
    emit_random_ops(&mut b, latch, &mut latch_env, &cells, rng, n_latch, false);

    let mul31 = c_u64(&mut b, latch, 31);
    let acc_mul = bin(&mut b, latch, BinaryOp::Mul, acc, mul31, U64, U64);
    let acc_add = bin(&mut b, latch, BinaryOp::Add, acc_mul, picked_u64, U64, U64);
    let next_pb_u64 = int_cast(&mut b, latch, next_pb, U32, U64);
    let next_acc = bin(
        &mut b,
        latch,
        BinaryOp::BitXor,
        acc_add,
        next_pb_u64,
        U64,
        U64,
    );

    let one_u32 = c_u32(&mut b, latch, 1);
    let next_iv = bin(&mut b, latch, BinaryOp::Add, iv, one_u32, U32, U32);
    let next_pair = make_pair(&mut b, latch, next_pa, next_pb);
    b.terminate(
        latch,
        RTerm::Goto(BlockTarget::new(header, vec![next_iv, next_acc, next_pair])),
    );

    let ep0 = b.op(
        exit,
        OpKind::Field {
            base: lpair,
            variant: None,
            field: 0,
        },
        I32,
        O,
    );
    let ep0_u64 = int_cast(&mut b, exit, ep0, I32, U64);
    let seed_7 = c_i64(&mut b, exit, 7);
    let cells_i64 = fold_cells_i64(&mut b, exit, seed_7, &cells);
    let cells_u64 = int_cast(&mut b, exit, cells_i64, I64, U64);
    let out1 = bin(&mut b, exit, BinaryOp::BitXor, acc, ep0_u64, U64, U64);
    let out2 = bin(&mut b, exit, BinaryOp::Add, out1, cells_u64, U64, U64);
    b.terminate(exit, RTerm::Return(Some(out2)));
    b.finish()
}

/// Archetype 2: Multi-way `SwitchInt` + `MaybeI32` enum construction + discriminant jump-threading
/// + dominated-guard GVN `BranchFold` + PEA enum scalarization.
fn gen_switch_and_enum_threading(seed: u64, rng: &mut Rng) -> Func {
    let mut b = FuncBuilder::new(item_id(seed), make_sig(vec![U32, I32, I32, U64], I64));
    let entry = FuncBuilder::ENTRY;
    let tag = b.param(U32, O);
    let a = b.param(I32, O);
    let bv = b.param(I32, O);
    let c = b.param(U64, O);

    let cells = alloc_init_cells(&mut b, entry, a, tag, rng);
    let mask7 = c_u32(&mut b, entry, 7);
    let tag_m = bin(&mut b, entry, BinaryOp::BitAnd, tag, mask7, U32, U32);

    let arm0 = b.block();
    let arm1 = b.block();
    let arm2 = b.block();
    let arm3 = b.block();
    let arm_def = b.block();
    let join = b.block();

    b.terminate(
        entry,
        RTerm::Switch {
            scrut: tag_m,
            scrut_ty: U32,
            cases: vec![
                SwitchCase::bare(0, arm0),
                SwitchCase::bare(1, arm1),
                SwitchCase::bare(2, arm2),
                SwitchCase::bare(3, arm3),
            ],
            default: BlockTarget::bare(arm_def),
        },
    );

    let j_maybe = b.block_param(join, MAYBE_I32, O);
    let j_acc = b.block_param(join, I32, O);
    let j_wide = b.block_param(join, I64, O);

    let arms = [arm0, arm1, arm2, arm3, arm_def];
    for (idx, &arm) in arms.iter().enumerate() {
        let mut arm_env = ValEnv::default();
        arm_env.push(U32, tag_m);
        arm_env.push(I32, a);
        arm_env.push(I32, bv);
        arm_env.push(U64, c);
        let n_arm = 2 + rng.usize_range(4);
        emit_random_ops(&mut b, arm, &mut arm_env, &cells, rng, n_arm, false);

        // Inside arm2, insert a dominated redundant switch on `tag_m == 2` so GVN BranchFold fires!
        let tail_bb = if idx == 2 && rng.chance(3, 4) {
            let dead_arm = b.block();
            let live_arm = b.block();
            let two = c_u32(&mut b, arm, 2);
            let is_two = bin(&mut b, arm, BinaryOp::Eq, tag_m, two, U32, BOOL);
            b.terminate(
                arm,
                RTerm::Switch {
                    scrut: is_two,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, live_arm)],
                    default: BlockTarget::bare(dead_arm),
                },
            );
            let dead_ret = c_i64(&mut b, dead_arm, -9999);
            b.terminate(dead_arm, RTerm::Return(Some(dead_ret)));
            live_arm
        } else {
            arm
        };

        let acc_v = arm_env.get_or_const(&mut b, tail_bb, I32, rng);
        let wide_raw = arm_env.get_or_const(&mut b, tail_bb, U64, rng);
        let wide_v = int_cast(&mut b, tail_bb, wide_raw, U64, I64);
        let maybe_v = if idx % 2 == 0 {
            make_maybe_some(&mut b, tail_bb, acc_v)
        } else {
            make_maybe_none(&mut b, tail_bb)
        };
        b.terminate(
            tail_bb,
            RTerm::Goto(BlockTarget::new(join, vec![maybe_v, acc_v, wide_v])),
        );
    }

    // Immediate discriminant switch on `j_maybe` triggers DCE jump-threading + PEA!
    let discr = b.op(join, OpKind::Discriminant(j_maybe), U32, O);
    let none_bb = b.block();
    let some_bb = b.block();
    b.terminate(
        join,
        RTerm::Switch {
            scrut: discr,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(1, some_bb)],
            default: BlockTarget::bare(none_bb),
        },
    );

    // None arm
    let n_res = mix_into_i64(&mut b, none_bb, j_wide, j_acc, I32);
    let n_final = fold_cells_i64(&mut b, none_bb, n_res, &cells);
    b.terminate(none_bb, RTerm::Return(Some(n_final)));

    // Some arm: extract payload field 0 of variant 1
    let payload = b.op(
        some_bb,
        OpKind::Field {
            base: j_maybe,
            variant: Some(1),
            field: 0,
        },
        I32,
        O,
    );
    let sum = bin(&mut b, some_bb, BinaryOp::Add, payload, j_acc, I32, I32);
    let s_res = mix_into_i64(&mut b, some_bb, j_wide, sum, I32);
    let s_final = fold_cells_i64(&mut b, some_bb, s_res, &cells);
    b.terminate(some_bb, RTerm::Return(Some(s_final)));
    b.finish()
}

/// Archetype 3: Scalarized raw-pointer slice iterator loop (`while ptr != end { ... ptr = ptr.add(1) }`),
/// directly exercising `opt::slice_iter` (+ `Witness::SliceCursorLoop`), `slice_forward`, `licm`, `gvn`, and `range`.
fn gen_slice_iter_loop(seed: u64, rng: &mut Rng) -> Func {
    let with_enumerate = rng.chance(1, 2);
    let use_subslice = rng.chance(1, 3);
    let mut b = FuncBuilder::new(item_id(seed), make_sig(vec![REF_SLICE_U32, U32, I32], U64));
    let entry = FuncBuilder::ENTRY;
    let source_param = b.param(REF_SLICE_U32, O);
    let k = b.param(U32, O);
    let bias = b.param(I32, O);

    let orig_len = b.op(
        entry,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: source_param,
            ty: REF_SLICE_U32,
        },
        U32,
        O,
    );
    // Optionally wrap through `SliceView(RawView(source, [Deref]), orig_len)` to exercise `slice_forward`!
    let source = if use_subslice {
        let base_raw = b.op(
            entry,
            OpKind::RawView {
                root: Root::Value(source_param),
                path: vec![Proj::Deref],
                mutable: false,
            },
            RAW_CONST_U32,
            O,
        );
        b.op(
            entry,
            OpKind::SliceView {
                ptr: base_raw,
                len: orig_len,
            },
            REF_SLICE_U32,
            O,
        )
    } else {
        source_param
    };

    let length = b.op(
        entry,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: source,
            ty: REF_SLICE_U32,
        },
        U32,
        O,
    );
    let raw = b.op(
        entry,
        OpKind::RawView {
            root: Root::Value(source),
            path: vec![Proj::Deref],
            mutable: false,
        },
        RAW_CONST_U32,
        O,
    );
    let end = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: raw,
            r: length,
            ty: RAW_CONST_U32,
        },
        RAW_CONST_U32,
        O,
    );

    let header = b.block();
    let body = b.block();
    let exit = b.block();

    let sum_init = int_cast(&mut b, entry, bias, I32, U64);
    let mut entry_args = vec![sum_init, raw];
    if with_enumerate {
        let idx_init = c_u32(&mut b, entry, 0);
        entry_args.push(idx_init);
    }
    b.terminate(entry, RTerm::Goto(BlockTarget::new(header, entry_args)));

    let sum_param = b.block_param(header, U64, O);
    let ptr_param = b.block_param(header, RAW_CONST_U32, O);
    let idx_param = with_enumerate.then(|| b.block_param(header, U32, O));

    let eq = bin(
        &mut b,
        header,
        BinaryOp::Eq,
        ptr_param,
        end,
        RAW_CONST_U32,
        BOOL,
    );
    b.terminate(
        header,
        RTerm::Switch {
            scrut: eq,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, body)],
            default: BlockTarget::bare(exit),
        },
    );

    let one = c_u32(&mut b, body, 1);
    let next_ptr = bin(
        &mut b,
        body,
        BinaryOp::Offset,
        ptr_param,
        one,
        RAW_CONST_U32,
        RAW_CONST_U32,
    );
    let item_ref = b.op(
        body,
        OpKind::BorrowView {
            root: Root::Value(ptr_param),
            path: vec![Proj::Deref],
            mutable: false,
        },
        REF_U32,
        O,
    );
    let elem = b.op(body, OpKind::Deref(item_ref), U32, O);
    let elem_xor = bin(&mut b, body, BinaryOp::BitXor, elem, k, U32, U32);
    let elem_u64 = int_cast(&mut b, body, elem_xor, U32, U64);
    let mul17 = c_u64(&mut b, body, 17);
    let step_acc = bin(&mut b, body, BinaryOp::Mul, sum_param, mul17, U64, U64);
    let mut next_sum = bin(&mut b, body, BinaryOp::Add, step_acc, elem_u64, U64, U64);

    let mut back_args = vec![next_sum, next_ptr];
    if let Some(ip) = idx_param {
        let ip_u64 = int_cast(&mut b, body, ip, U32, U64);
        next_sum = bin(&mut b, body, BinaryOp::BitXor, next_sum, ip_u64, U64, U64);
        back_args[0] = next_sum;
        let next_idx = bin(&mut b, body, BinaryOp::Add, ip, one, U32, U32);
        back_args.push(next_idx);
    }
    b.terminate(body, RTerm::Goto(BlockTarget::new(header, back_args)));
    b.terminate(exit, RTerm::Return(Some(sum_param)));
    b.finish()
}

/// Archetype 4: Pointer aliasing across block params, `Copy` + `SetField` independence,
/// and dynamic vs. disjoint array element aliasing.
fn gen_aliasing_and_copy_elision(seed: u64, rng: &mut Rng) -> Func {
    let mut b = FuncBuilder::new(item_id(seed), make_sig(vec![I32, U32, I32, BOOL], I64));
    let entry = FuncBuilder::ENTRY;
    let a = b.param(I32, O);
    let bv = b.param(U32, O);
    let c = b.param(I32, O);
    let sel = b.param(BOOL, O);

    let cp1 = b.cell(PAIR, false, O);
    let cp2 = b.cell(PAIR, false, O);
    let carr = b.cell(ARR_U32_4, false, O);

    let p1 = make_pair(&mut b, entry, a, bv);
    let p2 = make_pair(&mut b, entry, c, bv);
    b.effect(entry, OpKind::CellAlloc(cp1), O);
    b.effect(entry, OpKind::CellStore { cell: cp1, v: p1 }, O);
    b.effect(entry, OpKind::CellAlloc(cp2), O);
    b.effect(entry, OpKind::CellStore { cell: cp2, v: p2 }, O);

    let arr0 = make_arr4(&mut b, entry, [bv, bv, bv, bv]);
    b.effect(entry, OpKind::CellAlloc(carr), O);
    b.effect(
        entry,
        OpKind::CellStore {
            cell: carr,
            v: arr0,
        },
        O,
    );

    // 1. Fresh aggregate Copy + SetField independence stress (`copy_elide` + PEA!)
    let orig = make_pair(&mut b, entry, a, bv);
    let copy1 = b.op(entry, OpKind::Copy(orig), PAIR, O);
    let copy2 = b.op(entry, OpKind::Copy(orig), PAIR, O);
    let mutated_a = bin(&mut b, entry, BinaryOp::Add, a, c, I32, I32);
    b.effect(
        entry,
        OpKind::SetField {
            base: copy1,
            variant: None,
            field: 0,
            v: mutated_a,
        },
        O,
    );
    let orig_a = b.op(
        entry,
        OpKind::Field {
            base: orig,
            variant: None,
            field: 0,
        },
        I32,
        O,
    );
    let copy1_a = b.op(
        entry,
        OpKind::Field {
            base: copy1,
            variant: None,
            field: 0,
        },
        I32,
        O,
    );
    let copy2_a = b.op(
        entry,
        OpKind::Field {
            base: copy2,
            variant: None,
            field: 0,
        },
        I32,
        O,
    );

    // 2. Conditional aliasing pointer phi (`ptr` points to cp1.a OR cp2.a)
    let then_bb = b.block();
    let else_bb = b.block();
    let merge_bb = b.block();
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: sel,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(1, then_bb)],
            default: BlockTarget::bare(else_bb),
        },
    );

    let ptr1 = b.op(
        then_bb,
        OpKind::BorrowView {
            root: Root::Cell(cp1),
            path: vec![Proj::Field { field: 0, ty: I32 }],
            mutable: true,
        },
        MUT_REF_I32,
        O,
    );
    b.terminate(then_bb, RTerm::Goto(BlockTarget::new(merge_bb, vec![ptr1])));

    let ptr2 = b.op(
        else_bb,
        OpKind::BorrowView {
            root: Root::Cell(cp2),
            path: vec![Proj::Field { field: 0, ty: I32 }],
            mutable: true,
        },
        MUT_REF_I32,
        O,
    );
    b.terminate(else_bb, RTerm::Goto(BlockTarget::new(merge_bb, vec![ptr2])));

    let chosen_ptr = b.block_param(merge_bb, MUT_REF_I32, O);
    let pre1 = b.op(merge_bb, OpKind::CellLoad(cp1), PAIR, O);
    let pre1_a = b.op(
        merge_bb,
        OpKind::Field {
            base: pre1,
            variant: None,
            field: 0,
        },
        I32,
        O,
    );
    let k_xor = c_i32(&mut b, merge_bb, 0x55aa);
    let new_v = bin(&mut b, merge_bb, BinaryOp::BitXor, c, k_xor, I32, I32);
    // Potentially aliases `cp1.a`! GVN MUST NOT forward `pre1_a` past this StoreThrough!
    b.effect(
        merge_bb,
        OpKind::StoreThrough {
            ptr: chosen_ptr,
            v: new_v,
        },
        O,
    );
    let post1 = b.op(merge_bb, OpKind::CellLoad(cp1), PAIR, O);
    let post1_a = b.op(
        merge_bb,
        OpKind::Field {
            base: post1,
            variant: None,
            field: 0,
        },
        I32,
        O,
    );
    let post2 = b.op(merge_bb, OpKind::CellLoad(cp2), PAIR, O);
    let post2_a = b.op(
        merge_bb,
        OpKind::Field {
            base: post2,
            variant: None,
            field: 0,
        },
        I32,
        O,
    );

    // 3. Dynamic array index aliasing (`idx1 = (a as u32) & 3`, `idx2 = bv & 3`)
    let three = c_u32(&mut b, merge_bb, 3);
    let four = c_u32(&mut b, merge_bb, 4);
    let a_u32 = int_cast(&mut b, merge_bb, a, I32, U32);
    let idx1 = bin(&mut b, merge_bb, BinaryOp::BitAnd, a_u32, three, U32, U32);
    let idx2 = bin(&mut b, merge_bb, BinaryOp::BitAnd, bv, three, U32, U32);
    assert_bounds(&mut b, merge_bb, idx1, four);
    assert_bounds(&mut b, merge_bb, idx2, four);
    let p_idx1 = b.op(
        merge_bb,
        OpKind::BorrowView {
            root: Root::Cell(carr),
            path: vec![Proj::Index(idx1)],
            mutable: true,
        },
        MUT_REF_U32,
        O,
    );
    let p_idx2 = b.op(
        merge_bb,
        OpKind::BorrowView {
            root: Root::Cell(carr),
            path: vec![Proj::Index(idx2)],
            mutable: false,
        },
        REF_U32,
        O,
    );
    let r_before = b.op(merge_bb, OpKind::Deref(p_idx2), U32, O);
    let w_val = c_u32(&mut b, merge_bb, rng.u32_range(5000) + 7);
    b.effect(
        merge_bb,
        OpKind::StoreThrough {
            ptr: p_idx1,
            v: w_val,
        },
        O,
    );
    let r_after = b.op(merge_bb, OpKind::Deref(p_idx2), U32, O);

    // Mix everything so every single read is observable
    let mut acc = c_i64(&mut b, merge_bb, 19);
    for (v, ty) in [
        (orig_a, I32),
        (copy1_a, I32),
        (copy2_a, I32),
        (pre1_a, I32),
        (post1_a, I32),
        (post2_a, I32),
        (r_before, U32),
        (r_after, U32),
    ] {
        acc = mix_into_i64(&mut b, merge_bb, acc, v, ty);
    }
    b.terminate(merge_bb, RTerm::Return(Some(acc)));
    b.finish()
}

/// Archetype 5: 2-level nested loops with outer/inner LICM targets, explicit DivisionByZero /
/// Overflow trap asserts, and inner-loop early exit.
fn gen_nested_loops_and_traps(seed: u64, rng: &mut Rng) -> Func {
    let test_div_trap = rng.chance(1, 3);
    let test_ovf_trap = rng.chance(1, 3);
    let mut b = FuncBuilder::new(item_id(seed), make_sig(vec![U32, U32, I32, I32], I64));
    let entry = FuncBuilder::ENTRY;
    let outer_raw = b.param(U32, O);
    let inner_raw = b.param(U32, O);
    let x = b.param(I32, O);
    let d = b.param(I32, O);

    let three = c_u32(&mut b, entry, 3);
    let outer_lim = bin(&mut b, entry, BinaryOp::BitAnd, outer_raw, three, U32, U32);
    let inner_lim = bin(&mut b, entry, BinaryOp::BitAnd, inner_raw, three, U32, U32);

    let inv_c = b.cell(I32, false, O);
    b.effect(entry, OpKind::CellAlloc(inv_c), O);
    b.effect(entry, OpKind::CellStore { cell: inv_c, v: x }, O);

    let outer_h = b.block();
    let outer_body = b.block();
    let inner_h = b.block();
    let inner_body = b.block();
    let outer_latch = b.block();
    let exit = b.block();

    let z_u32 = c_u32(&mut b, entry, 0);
    let z_i64 = c_i64(&mut b, entry, 0);
    b.terminate(
        entry,
        RTerm::Goto(BlockTarget::new(outer_h, vec![z_u32, z_i64])),
    );

    let oi = b.block_param(outer_h, U32, O);
    let oacc = b.block_param(outer_h, I64, O);
    let ocond = bin(&mut b, outer_h, BinaryOp::Lt, oi, outer_lim, U32, BOOL);
    b.terminate(
        outer_h,
        RTerm::Switch {
            scrut: ocond,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(1, outer_body)],
            default: BlockTarget::bare(exit),
        },
    );

    let o_zero = c_u32(&mut b, outer_body, 0);
    b.terminate(
        outer_body,
        RTerm::Goto(BlockTarget::new(inner_h, vec![o_zero, oacc])),
    );

    let ii = b.block_param(inner_h, U32, O);
    let iacc = b.block_param(inner_h, I64, O);
    let icond = bin(&mut b, inner_h, BinaryOp::Lt, ii, inner_lim, U32, BOOL);
    b.terminate(
        inner_h,
        RTerm::Switch {
            scrut: icond,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(1, inner_body)],
            default: BlockTarget::bare(outer_latch),
        },
    );

    // Outer-invariant & inner-invariant computations inside inner_body (2-level LICM!)
    let inv_load = b.op(inner_body, OpKind::CellLoad(inv_c), I32, O);
    let c11 = c_i32(&mut b, inner_body, 11);
    let outer_inv = bin(&mut b, inner_body, BinaryOp::Add, inv_load, c11, I32, I32);
    let oi_i32 = int_cast(&mut b, inner_body, oi, U32, I32);
    let c5 = c_i32(&mut b, inner_body, 5);
    let inner_inv = bin(&mut b, inner_body, BinaryOp::Mul, oi_i32, c5, I32, I32);

    let step_i32 = if test_div_trap {
        let zero_i32 = c_i32(&mut b, inner_body, 0);
        let nonzero = bin(&mut b, inner_body, BinaryOp::Ne, d, zero_i32, I32, BOOL);
        b.effect(
            inner_body,
            OpKind::Assert {
                cond: nonzero,
                expected: true,
                msg: RAssertMessage::DivisionByZero(outer_inv),
                track_caller: CallerLocation::None,
            },
            O,
        );
        // Prevent signed MIN / -1 UB by shifting the numerator
        let one_sh = c_u32(&mut b, inner_body, 1);
        let safe_num = bin(
            &mut b,
            inner_body,
            BinaryOp::Shr,
            outer_inv,
            one_sh,
            I32,
            I32,
        );
        bin(&mut b, inner_body, BinaryOp::Div, safe_num, d, I32, I32)
    } else if test_ovf_trap {
        let chk = bin(
            &mut b,
            inner_body,
            BinaryOp::AddWithOverflow,
            outer_inv,
            inner_inv,
            I32,
            I32_BOOL,
        );
        let val = b.op(
            inner_body,
            OpKind::Field {
                base: chk,
                variant: None,
                field: 0,
            },
            I32,
            O,
        );
        let ovf = b.op(
            inner_body,
            OpKind::Field {
                base: chk,
                variant: None,
                field: 1,
            },
            BOOL,
            O,
        );
        b.effect(
            inner_body,
            OpKind::Assert {
                cond: ovf,
                expected: false,
                msg: RAssertMessage::Overflow {
                    op: BinaryOp::Add,
                    left: outer_inv,
                    right: inner_inv,
                },
                track_caller: CallerLocation::None,
            },
            O,
        );
        val
    } else {
        bin(
            &mut b,
            inner_body,
            BinaryOp::BitXor,
            outer_inv,
            inner_inv,
            I32,
            I32,
        )
    };

    let next_iacc = mix_into_i64(&mut b, inner_body, iacc, step_i32, I32);
    let next_iacc = mix_into_i64(&mut b, inner_body, next_iacc, ii, U32);
    let one_ii = c_u32(&mut b, inner_body, 1);
    let next_ii = bin(&mut b, inner_body, BinaryOp::Add, ii, one_ii, U32, U32);
    b.terminate(
        inner_body,
        RTerm::Goto(BlockTarget::new(inner_h, vec![next_ii, next_iacc])),
    );

    let one_oi = c_u32(&mut b, outer_latch, 1);
    let next_oi = bin(&mut b, outer_latch, BinaryOp::Add, oi, one_oi, U32, U32);
    b.terminate(
        outer_latch,
        RTerm::Goto(BlockTarget::new(outer_h, vec![next_oi, iacc])),
    );

    b.terminate(exit, RTerm::Return(Some(oacc)));
    b.finish()
}

/// Archetype 6: General random multi-block DAG (5..8 blocks) with arbitrary forward merges,
/// multi-way switches, a fuel-bounded back-edge loop, and randomized SSA ops.
fn gen_random_multiblock_dag(seed: u64, rng: &mut Rng) -> Func {
    let mut b = FuncBuilder::new(item_id(seed), make_sig(vec![I32, U32, I64, U64, BOOL], I64));
    let entry = FuncBuilder::ENTRY;
    let p_i32 = b.param(I32, O);
    let p_u32 = b.param(U32, O);
    let p_i64 = b.param(I64, O);
    let p_u64 = b.param(U64, O);
    let p_bool = b.param(BOOL, O);

    let cells = alloc_init_cells(&mut b, entry, p_i32, p_u32, rng);

    let num_mid = 3 + rng.usize_range(4); // 3..6 middle blocks + entry + exit
    let mut mids = Vec::with_capacity(num_mid);
    let mut mid_params = Vec::with_capacity(num_mid);
    for _ in 0..num_mid {
        let bb = b.block();
        let bi = b.block_param(bb, I32, O);
        let bu = b.block_param(bb, U32, O);
        let b64 = b.block_param(bb, I64, O);
        let fuel = b.block_param(bb, U32, O);
        mids.push(bb);
        mid_params.push((bi, bu, b64, fuel));
    }
    let exit = b.block();
    let exit_acc = b.block_param(exit, I64, O);

    let mut entry_env = ValEnv::default();
    entry_env.push(I32, p_i32);
    entry_env.push(U32, p_u32);
    entry_env.push(I64, p_i64);
    entry_env.push(U64, p_u64);
    entry_env.push(BOOL, p_bool);
    let n_dag_entry = 3 + rng.usize_range(4);
    emit_random_ops(
        &mut b,
        entry,
        &mut entry_env,
        &cells,
        rng,
        n_dag_entry,
        false,
    );

    let init_fuel = c_u32(&mut b, entry, 2 + rng.u32_range(3));
    let e_i = entry_env.get_or_const(&mut b, entry, I32, rng);
    let e_u = entry_env.get_or_const(&mut b, entry, U32, rng);
    let e_64 = entry_env.get_or_const(&mut b, entry, I64, rng);
    b.terminate(
        entry,
        RTerm::Goto(BlockTarget::new(mids[0], vec![e_i, e_u, e_64, init_fuel])),
    );

    for idx in 0..num_mid {
        let bb = mids[idx];
        let (bi, bu, b64, fuel) = mid_params[idx];
        let mut env = ValEnv::default();
        env.push(I32, p_i32);
        env.push(U32, p_u32);
        env.push(I64, p_i64);
        env.push(U64, p_u64);
        env.push(BOOL, p_bool);
        env.push(I32, bi);
        env.push(U32, bu);
        env.push(I64, b64);
        env.push(U32, fuel);

        let n_mid = 3 + rng.usize_range(5);
        emit_random_ops(&mut b, bb, &mut env, &cells, rng, n_mid, false);

        let oi = env.get_or_const(&mut b, bb, I32, rng);
        let ou = env.get_or_const(&mut b, bb, U32, rng);
        let o64 = env.get_or_const(&mut b, bb, I64, rng);
        let o64_mixed = mix_into_i64(&mut b, bb, o64, oi, I32);

        if idx + 1 == num_mid {
            // Final middle block: optional fuel-bounded back-edge to block 0!
            let zero = c_u32(&mut b, bb, 0);
            let one = c_u32(&mut b, bb, 1);
            let has_fuel = bin(&mut b, bb, BinaryOp::Gt, fuel, zero, U32, BOOL);
            let next_fuel = bin(&mut b, bb, BinaryOp::Sub, fuel, one, U32, U32);
            b.terminate(
                bb,
                RTerm::Switch {
                    scrut: has_fuel,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::new(mids[0], vec![oi, ou, o64_mixed, next_fuel]),
                    }],
                    default: BlockTarget::new(exit, vec![o64_mixed]),
                },
            );
        } else {
            let remaining = num_mid - (idx + 1);
            if remaining >= 2 && rng.chance(2, 3) {
                let t1 = mids[idx + 1];
                let t2 = mids[idx + 1 + 1 + rng.usize_range(remaining - 1)];
                let sel = env.get_or_const(&mut b, bb, U32, rng);
                let mask3 = c_u32(&mut b, bb, 3);
                let sel_m = bin(&mut b, bb, BinaryOp::BitAnd, sel, mask3, U32, U32);
                b.terminate(
                    bb,
                    RTerm::Switch {
                        scrut: sel_m,
                        scrut_ty: U32,
                        cases: vec![
                            SwitchCase {
                                value: 0,
                                target: BlockTarget::new(t1, vec![oi, ou, o64_mixed, fuel]),
                            },
                            SwitchCase {
                                value: 1,
                                target: BlockTarget::new(exit, vec![o64_mixed]),
                            },
                        ],
                        default: BlockTarget::new(t2, vec![oi, ou, o64_mixed, fuel]),
                    },
                );
            } else {
                let target = mids[idx + 1];
                b.terminate(
                    bb,
                    RTerm::Goto(BlockTarget::new(target, vec![oi, ou, o64_mixed, fuel])),
                );
            }
        }
    }

    let final_val = fold_cells_i64(&mut b, exit, exit_acc, &cells);
    b.terminate(exit, RTerm::Return(Some(final_val)));
    b.finish()
}

// ---------------------------------------------------------------------------
// Differential Verification & JS-AST Lowering Helpers
// ---------------------------------------------------------------------------

fn reject_call(
    callee: &mires_object::jir::semantic::DirectItemRef,
    _: Vec<Value>,
) -> Result<Value, Trap> {
    Err(Trap::Hook(format!(
        "unexpected call to {:?}",
        callee.link_name
    )))
}

fn check_semantic_equivalence(
    seed: u64,
    label: &str,
    before: &Func,
    after: &Func,
    interns: &Interns,
    sig: FuzzSig,
) {
    let cases = build_input_cases(sig, seed);
    let mut hooks = Hooks::new(&reject_call);
    hooks.step_limit = 50_000;
    if let Err(diff) = compare_funcs(before, after, &interns.types, interns, &hooks, &cases) {
        panic!("SSA fuzz semantic mismatch (seed={seed}, {label}):\n{diff}");
    }
    // Also verify no input hit Trap::Ub, Trap::Malformed, or Trap::Steps (only Ok or Trap::Assert).
    for (idx, make_args) in cases.iter().enumerate() {
        let mut heap = Heap::new();
        let args = make_args(&mut heap);
        let mut interp =
            mires_interp::ReprInterpreter::new(before, &interns.types, interns, &hooks, &mut heap);
        let ret = interp.run(args);
        if let Err(ref trap) = ret {
            assert!(
                matches!(trap, Trap::Assert(_)),
                "seed={seed} ({label}) case #{idx} hit unexpected non-Assert trap in baseline: {trap:?}"
            );
        }
    }
}

fn lower_and_verify_ast(
    name: &str,
    func: &crate::jir::repr::VerifiedFunc<PreAbi>,
    interns: &Interns,
    profile: Profile,
) {
    let js_name = JsName::new(name.to_owned());
    let summary = ItemSummary::synthetic_available(js_name.clone(), None);
    let body = Body::Function(FnBody {
        item: func.item,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
        signature: func.sig.clone(),
    });
    let items = crate::lower::js::host::ItemIndex::new();
    let vtables = crate::lower::js::unsize::VtableIndex::new();
    let opts = Opts::for_profile(profile);
    let input = LowerInput {
        name: &js_name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns,
        table: &interns.types,
        opts: &opts,
        items: &items,
        drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
        vtables: &vtables,
        phase: LoweringPhase::BuildOnly,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        heap: None,
        nested_clone: NestedClone::default(),
        str_repr: StrWireRepr::default(),
        track_panic_unwind: false,
    };
    let lowered = lower_func(&input, func)
        .unwrap_or_else(|decline| panic!("lower_func declined `{name}`: {decline:?}"));
    let cfg = VerifyConfig::default();
    if let Err(errs) = verify_decl(&lowered.decl, &cfg) {
        panic!(
            "verify_ast failed for `{name}`:\n{}\nJS:\n{}",
            crate::lower::js::verify_ast::format_errors(&errs),
            jsast::stmt_to_string(&lowered.decl),
        );
    }
}

fn run_ablation_pass_subset(seed: u64, base: &Func, interns: &Interns, rng: &mut Rng) -> Func {
    let table = &interns.types;
    let mut func = base.clone();
    let dce_opts = dce::Options::with_policy(rng.chance(3, 4), rng.chance(3, 4), None);

    // Pick a randomized subset of individual passes and run them with step verification + witness checks
    let steps = [0u8, 1, 2, 3, 4, 5, 6, 7];
    for &step in &steps {
        if !rng.chance(3, 5) {
            continue;
        }
        let mut witnesses = WitnessBatch::new();
        match step {
            0 => {
                let _ = partial_escape::promote_cell_borrows(&mut func, table);
            }
            1 => {
                let _ = dce::run_with_interns(
                    &mut func,
                    table,
                    interns,
                    &dce_opts,
                    &mut witnesses.closed,
                );
            }
            2 => {
                let _ = partial_escape::run_with_options(
                    &mut func,
                    table,
                    Some(interns),
                    SinkPureMode::Disabled,
                );
                let _ = partial_escape::unbox_cells(&mut func, table);
            }
            3 => {
                let lowered = slice_iter::run(&mut func, table);
                if !lowered.is_empty() {
                    let slice_witnesses: Vec<AnchoredWitness> = lowered
                        .iter()
                        .map(slice_iter::SliceIteratorLoop::to_witness)
                        .collect();
                    witness::check_anchored_with_effects(
                        &slice_witnesses,
                        &func,
                        table,
                        Some(interns),
                        None,
                        None,
                    )
                    .unwrap_or_else(|err| {
                        panic!("seed={seed} ablation slice_iter failed witness check: {err}")
                    });
                    // Mirror `pipeline::run_slice_iter`: compact orphaned adapter ValueIds via
                    // cleanup DCE right after checking `SliceCursorLoop` witnesses.
                    let _ = dce::run_with_interns(
                        &mut func,
                        table,
                        interns,
                        &dce_opts,
                        &mut witnesses.closed,
                    );
                }
            }
            4 => {
                let _ = slice_forward::run(&mut func, table);
            }
            5 => {
                let _ =
                    licm::run_with_dynamic_witness(&mut func, table, Some(interns), None, false);
            }
            6 => {
                let _ = gvn::run_with_dynamic_witness(
                    &mut func,
                    table,
                    Some(interns),
                    None,
                    &mut witnesses.closed,
                    false,
                );
            }
            _ => {
                let _ = range::run_with_dynamic_witnesses(
                    &mut func,
                    table,
                    interns,
                    None,
                    None,
                    &mut witnesses,
                    None,
                );
            }
        }
        func.verify_with_interns(interns).unwrap_or_else(|err| {
            panic!("seed={seed} ablation step {step} broke SSA verification: {err}")
        });
        if !witnesses.is_empty() {
            witnesses
                .check_with_effects(&func, table, Some(interns), None, None)
                .unwrap_or_else(|err| {
                    panic!("seed={seed} ablation step {step} failed witness check: {err}")
                });
        }
    }
    if rng.chance(1, 2) {
        let _ = partial_escape::sink_pure_ops(&mut func, table);
        func.verify_with_interns(interns).unwrap_or_else(|err| {
            panic!("seed={seed} sink_pure_ops broke SSA verification: {err}")
        });
    }
    func
}

// ---------------------------------------------------------------------------
// Test Entrypoints
// ---------------------------------------------------------------------------

#[test]
fn ssa_fuzz_full_pipeline_and_witnesses() {
    let seeds = configured_seeds(120);
    let interns = build_fuzz_interns();
    let opts = Opts {
        optimizer: OptimizerConfig::on(),
        ..Opts::default()
    };

    let mut total_dce = 0u64;
    let mut total_sroa = 0u64;
    let mut total_asserts = 0u64;
    let mut total_slice_iter = 0u64;
    let mut total_witnesses = 0u64;

    for seed in 0..seeds {
        let generated = generate_func(seed);
        let verified_in = generated
            .func
            .clone()
            .into_verified_with_interns::<PreAbi>(&interns)
            .unwrap_or_else(|err| {
                panic!(
                    "seed={seed} ({}) generated invalid input SSA: {err}",
                    generated.archetype
                )
            });

        let mut stats = OptStats::default();
        let verified_out = optimize_verified_with_facts_and_effects(
            verified_in,
            &interns.types,
            &interns,
            &opts,
            None,
            None,
            &mut stats,
        )
        .unwrap_or_else(|decline| {
            panic!(
                "seed={seed} ({}) full pipeline declined: {decline:?}",
                generated.archetype
            )
        });

        assert_eq!(
            stats.witnesses_failed, 0,
            "seed={seed} ({}) recorded witness failures",
            generated.archetype
        );
        verified_out
            .as_func()
            .verify_with_interns(&interns)
            .unwrap_or_else(|err| {
                panic!(
                    "seed={seed} ({}) post-opt SSA failed verification: {err}",
                    generated.archetype
                )
            });

        check_semantic_equivalence(
            seed,
            generated.archetype,
            &generated.func,
            verified_out.as_func(),
            &interns,
            generated.sig,
        );

        if stats.ast_dce_changed {
            total_dce += 1;
        }
        if stats.sroa_changed {
            total_sroa += 1;
        }
        total_asserts += u64::from(stats.asserts_removed);
        total_slice_iter += u64::from(stats.slice_iterator_loops_would_lower);
        total_witnesses += u64::from(stats.witnesses_recorded);
    }

    // Ensure the fuzz corpus genuinely exercises every major SSA pass when running >= 21 seeds.
    if seeds >= 21 {
        assert!(total_dce > 0, "expected ast_dce to fire on fuzz corpus");
        assert!(total_sroa > 0, "expected sroa/PEA to fire on fuzz corpus");
        assert!(
            total_asserts > 0,
            "expected range BCE to eliminate asserts on fuzz corpus"
        );
        assert!(
            total_slice_iter > 0,
            "expected slice_iter to lower loops on fuzz corpus"
        );
        assert!(
            total_witnesses > 0,
            "expected witnesses to be recorded and verified"
        );
    }
    eprintln!(
        "[ssa_fuzz] seeds={seeds} dce={total_dce} sroa={total_sroa} asserts_removed={total_asserts} slice_iter={total_slice_iter} witnesses_verified={total_witnesses} failures=0"
    );
}

#[test]
fn ssa_fuzz_dynamic_witness_mode() {
    let seeds = configured_seeds(80);
    let interns = build_fuzz_interns();
    let opts = Opts {
        optimizer: OptimizerConfig::on(),
        ..Opts::default()
    };

    let _dw_guard = ScopedDynamicWitness::enable();
    for seed in 0..seeds {
        let generated = generate_func(seed);
        let verified_in = generated
            .func
            .clone()
            .into_verified_with_interns::<PreAbi>(&interns)
            .expect("generated SSA must verify");
        let mut stats = OptStats::default();
        let verified_out = optimize_verified_with_facts_and_effects(
            verified_in,
            &interns.types,
            &interns,
            &opts,
            None,
            None,
            &mut stats,
        )
        .unwrap_or_else(|decline| {
            panic!(
                "seed={seed} ({}) dynamic_witness pipeline declined: {decline:?}",
                generated.archetype
            )
        });
        assert_eq!(stats.witnesses_failed, 0);
        verified_out
            .as_func()
            .verify_with_interns(&interns)
            .expect("dynamic_witness output must verify");

        check_semantic_equivalence(
            seed,
            "dynamic_witness",
            &generated.func,
            verified_out.as_func(),
            &interns,
            generated.sig,
        );
    }
}

#[test]
fn ssa_fuzz_pass_subset_ablation() {
    let seeds = configured_seeds(60);
    let interns = build_fuzz_interns();
    let masks = [
        OptimizerPassMask::NONE.with(crate::opts::OptimizerPass::AstDce),
        OptimizerPassMask::NONE.with(crate::opts::OptimizerPass::Sroa),
        OptimizerPassMask::ALL,
    ];

    for seed in 0..seeds {
        let generated = generate_func(seed);
        let mut rng = Rng::new(seed.wrapping_mul(0x9e37_79b9) ^ 0xdead_beef);

        // 1. Pipeline-level OptimizerPassMask subset
        let mask = masks[(seed as usize) % masks.len()];
        let opts = Opts {
            optimizer: OptimizerConfig::On {
                passes: mask,
                weight_alloc: OptimizerConfig::on().weight_alloc(),
            },
            ..Opts::default()
        };
        let verified_in = generated
            .func
            .clone()
            .into_verified_with_interns::<PreAbi>(&interns)
            .expect("input verifies");
        let mut stats = OptStats::default();
        let mask_out = optimize_verified_with_facts_and_effects(
            verified_in,
            &interns.types,
            &interns,
            &opts,
            None,
            None,
            &mut stats,
        )
        .unwrap_or_else(|decline| panic!("seed={seed} mask={mask:?} declined: {decline:?}"));
        assert_eq!(stats.witnesses_failed, 0);
        check_semantic_equivalence(
            seed,
            "ablation_mask",
            &generated.func,
            mask_out.as_func(),
            &interns,
            generated.sig,
        );

        // 2. Direct randomized individual pass subset with explicit verify + witness checks
        let direct_out = run_ablation_pass_subset(seed, &generated.func, &interns, &mut rng);
        check_semantic_equivalence(
            seed,
            "ablation_direct",
            &generated.func,
            &direct_out,
            &interns,
            generated.sig,
        );
    }
}

#[test]
fn ssa_fuzz_js_lowering_and_ast_verify() {
    let seeds = configured_seeds(28);
    let interns = build_fuzz_interns();
    let opts = Opts {
        optimizer: OptimizerConfig::on(),
        ..Opts::default()
    };

    for seed in 0..seeds {
        let generated = generate_func(seed);
        let verified_in = generated
            .func
            .clone()
            .into_verified_with_interns::<PreAbi>(&interns)
            .expect("input verifies");

        // Lower unoptimized SSA in Dev profile and verify JS-AST invariants
        lower_and_verify_ast(
            &format!("fuzz_unopt_{seed}"),
            &verified_in,
            &interns,
            Profile::Dev,
        );

        // Lower optimized SSA in ReleaseSpeed profile and verify JS-AST invariants
        let mut stats = OptStats::default();
        let verified_out = optimize_verified_with_facts_and_effects(
            verified_in,
            &interns.types,
            &interns,
            &opts,
            None,
            None,
            &mut stats,
        )
        .expect("optimize ok");
        assert_eq!(stats.witnesses_failed, 0);
        lower_and_verify_ast(
            &format!("fuzz_opt_{seed}"),
            &verified_out,
            &interns,
            Profile::ReleaseSpeed,
        );

        // Also verify dynamic_witness lowered JS-AST on every 4th seed
        if seed % 4 == 0 {
            let _dw_guard = ScopedDynamicWitness::enable();
            let v_in_dw = generated
                .func
                .into_verified_with_interns::<PreAbi>(&interns)
                .expect("input verifies");
            let mut dw_stats = OptStats::default();
            let v_out_dw = optimize_verified_with_facts_and_effects(
                v_in_dw,
                &interns.types,
                &interns,
                &opts,
                None,
                None,
                &mut dw_stats,
            )
            .expect("dw optimize ok");
            assert_eq!(dw_stats.witnesses_failed, 0);
            lower_and_verify_ast(
                &format!("fuzz_dw_{seed}"),
                &v_out_dw,
                &interns,
                Profile::ReleaseSpeed,
            );
        }
    }
}
