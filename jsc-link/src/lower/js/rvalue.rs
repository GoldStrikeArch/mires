//! Operators, casts, aggregates, discriminants, and pointer coercions that require no vtable name.

use std::collections::{BTreeMap, BTreeSet};

use jsc_runtime::rt_helper::ShimHelper;
use mires_jir_ssa::repr::{Func, OpKind, ValueId};
use mires_jsast::evaluation::OperandEvaluation;
use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt};
use mires_jsast::ptr;
use rcgjs_object::index_vec::IndexVec;
use rcgjs_object::jir::decline::OpClass;
use rcgjs_object::jir::semantic::{BinaryOp, CastKind, UnaryOp};
use rcgjs_object::jir::types::{
    AdtKind, EnumRepr, EnumTagLayout, FieldKey, FloatWidth, IntRepr, IntWidth, TypeId, TypeKind,
    TypeTable,
};

use super::call::Lowered;
use super::value::{self, mask, mask_ty, TAG};
use super::{decline, shim_call, JsCx, Res};

/// The JavaScript operator of an overflow-reporting operator, applied at full precision.
fn overflow_operator(op: BinaryOp) -> Option<JsBinOp> {
    match op {
        BinaryOp::AddWithOverflow => Some(JsBinOp::Add),
        BinaryOp::SubWithOverflow => Some(JsBinOp::Sub),
        BinaryOp::MulWithOverflow => Some(JsBinOp::Mul),
        _ => None,
    }
}

/// Whether `op` at `ty` can carry its `(T, bool)` pair as the exact JavaScript result `x` alone:
/// the wrapped half is then `mask(x)` and the flag `mask(x) !== x`.
///
/// Every sum and difference can: two integers of at most 32 bits add exactly in a double, and a
/// `BigInt` result is exact by construction. So can a product of at most 16 bits (below 2^32) or
/// in `BigInt`. A 32 bit product cannot — the double rounds away the low bits a wrap keeps — so
/// it is carried only when one half is read ([`PairCarrier::Wrapped`], [`PairCarrier::Overflowed`])
/// and keeps the array form of [`JsCx::binary`] otherwise.
fn exact_overflow(table: &TypeTable, op: BinaryOp, ty: TypeId) -> bool {
    let Some((_, bits)) = table.int_info(ty) else {
        return false;
    };
    let limit = if op == BinaryOp::MulWithOverflow {
        16
    } else {
        32
    };
    overflow_operator(op).is_some() && (table.int_repr(ty) == IntRepr::BigInt || bits <= limit)
}

/// Whether `op` at `ty` is the one overflow operator [`exact_overflow`] refuses: a product of 32
/// bit numbers.
fn product_32(table: &TypeTable, op: BinaryOp, ty: TypeId) -> bool {
    op == BinaryOp::MulWithOverflow
        && table.int_repr(ty) == IntRepr::Number
        && table.int_info(ty).is_some_and(|(_, bits)| bits == 32)
}

/// How an overflow pair that is never built is spelled.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PairCarrier {
    /// The exact `l op r` ([`exact_overflow`]): `.0` reads `mask(x)` and `.1` `mask(x) !== x`.
    Exact,
    /// A 32 bit product only `.0` of which is read: the wrapped `mask(Math.imul(l, r))` itself.
    Wrapped,
    /// A 32 bit product only `.1` of which is read: the flag `mask(Math.imul(l, r)) !== l * r`
    /// itself.
    Overflowed,
}

/// A value of a pair family that is never built: the result of the overflow op `root`, or a
/// `Move`/`Copy` of a member, all spelled by the same `carrier`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct CarriedPair {
    pub root: ValueId,
    pub carrier: PairCarrier,
}

/// The overflow pairs of `func` that are never built, by every value of their family.
///
/// A family is a result of `AddWithOverflow` or a sibling, plus every `Move`/`Copy` of a member
/// (a copy of a value nobody mutates is the same value). It is carried when every use of every
/// member is a `Field` projection of `.0` or `.1` or such a `Move`/`Copy` — the
/// `let (r, o) = a.overflowing_add(b)` and `checked_*` shape. Any other use — a block argument,
/// a return, a call argument, an aggregate field, a store, a borrow — needs the real pair and
/// keeps the array. A 32 bit product is carried only when one of its halves is never read.
/// Unsigned sums usually never get here: `opt::dce` already splits a projected one into a
/// wrapped add and a comparison.
pub(super) fn carried_overflow_pairs(
    func: &Func,
    table: &TypeTable,
) -> BTreeMap<ValueId, CarriedPair> {
    let ops = || func.blocks.iter().flat_map(|block| block.all_ops());
    let roots: BTreeMap<ValueId, (BinaryOp, TypeId)> = ops()
        .filter_map(|op| match (op.result, &op.kind) {
            (Some(result), OpKind::Binary { op, ty, .. })
                if exact_overflow(table, *op, *ty) || product_32(table, *op, *ty) =>
            {
                Some((result, (*op, *ty)))
            }
            _ => None,
        })
        .collect();
    if roots.is_empty() {
        return BTreeMap::new();
    }
    let n = func.values.len();
    let mut root_of: IndexVec<ValueId, Option<ValueId>> = IndexVec::from_elem(None, n);
    for &root in roots.keys() {
        if let Some(slot) = root_of.get_mut(root) {
            *slot = Some(root);
        }
    }
    // Blocks are not in dominance order, so a copy of a copy may be seen before its source is.
    loop {
        let mut grew = false;
        for op in ops() {
            if let (Some(result), OpKind::Move(source) | OpKind::Copy(source)) =
                (op.result, &op.kind)
            {
                if let Some(root) = root_of.get(*source).copied().flatten() {
                    if let Some(slot) = root_of.get_mut(result) {
                        if slot.is_none() {
                            *slot = Some(root);
                            grew = true;
                        }
                    }
                }
            }
        }
        if !grew {
            break;
        }
    }
    let mut read: BTreeMap<ValueId, [bool; 2]> = BTreeMap::new();
    let mut escaped: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n);
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Field {
                    base,
                    variant: None,
                    field: field @ (0 | 1),
                } if root_of.get(*base).copied().flatten().is_some() => {
                    let root = root_of[*base].expect("checked Some above");
                    read.entry(root).or_default()[*field as usize] = true;
                }
                OpKind::Move(source) | OpKind::Copy(source)
                    if root_of.get(*source).copied().flatten().is_some() => {}
                kind => kind.for_each_use(|v| {
                    if let Some(root) = root_of.get(v).copied().flatten() {
                        escaped[root] = true;
                    }
                }),
            }
        }
        block.term.for_each_use(|v| {
            if let Some(root) = root_of.get(v).copied().flatten() {
                escaped[root] = true;
            }
        });
    }
    let carriers: BTreeMap<ValueId, PairCarrier> = roots
        .into_iter()
        .filter(|(root, _)| !escaped.get(*root).copied().unwrap_or(false))
        .filter_map(|(root, (op, ty))| {
            let carrier = if exact_overflow(table, op, ty) {
                PairCarrier::Exact
            } else {
                match read.get(&root).copied().unwrap_or_default() {
                    [true, true] => return None,
                    [false, true] => PairCarrier::Overflowed,
                    _ => PairCarrier::Wrapped,
                }
            };
            Some((root, carrier))
        })
        .collect();
    root_of
        .iter_enumerated()
        .filter_map(|(value, &root)| {
            let root = root?;
            let carrier = *carriers.get(&root)?;
            Some((value, CarriedPair { root, carrier }))
        })
        .collect()
}

/// Unsigned 32-bit (`u32`/`usize`) SSA values whose consumers all depend only on their low 32
/// bits, so they may stay in signed `Int32` instead of emitting a trailing `>>> 0`.
pub(super) fn int32_only_values(
    func: &Func,
    table: &TypeTable,
    interns: &rcgjs_object::jir::interns::Interns,
    carried_pairs: &BTreeMap<ValueId, CarriedPair>,
) -> IndexVec<ValueId, bool> {
    let n = func.values.len();
    if n == 0 {
        return IndexVec::new();
    }
    let is_u32_num = |ty: TypeId| {
        table.int_repr(ty) == IntRepr::Number && table.int_info(ty) == Some((false, 32))
    };
    let is_32_num = |ty: TypeId| {
        table.int_repr(ty) == IntRepr::Number
            && table.int_info(ty).is_some_and(|(_, bits)| bits == 32)
    };

    let mut set = IndexVec::from_elem(false, n);
    let mut has_any = false;
    for (block_id, block) in func.blocks.iter_enumerated() {
        // Non-entry block parameters of type `u32`/`usize` can also be `int32_only` when every
        // consumer only reads their low 32 bits; incoming edges may supply either signed `Int32`
        // or unsigned `Uint32` since all bit-rep-only consumers agree on both.
        if block_id.0 > 0 {
            for &param in &block.params {
                if !carried_pairs.contains_key(&param) && is_u32_num(func.values[param].ty) {
                    set[param] = true;
                    has_any = true;
                }
            }
        }
        for op in block.all_ops() {
            let Some(result) = op.result else { continue };
            if carried_pairs.contains_key(&result) {
                continue;
            }
            let result_ty = func.values[result].ty;
            if !is_u32_num(result_ty) {
                continue;
            }
            let eligible = match &op.kind {
                OpKind::Binary { op, .. } => matches!(
                    op,
                    BinaryOp::BitAnd
                        | BinaryOp::BitOr
                        | BinaryOp::BitXor
                        | BinaryOp::Shl
                        | BinaryOp::ShlUnchecked
                        | BinaryOp::Shr
                        | BinaryOp::ShrUnchecked
                        | BinaryOp::Add
                        | BinaryOp::AddUnchecked
                        | BinaryOp::Sub
                        | BinaryOp::SubUnchecked
                        | BinaryOp::Mul
                        | BinaryOp::MulUnchecked
                ),
                OpKind::Unary {
                    op: UnaryOp::Not | UnaryOp::Neg,
                    ..
                } => true,
                OpKind::Intrinsic { name, .. } => interns.str(*name).is_some_and(|iname| {
                    matches!(
                        iname,
                        "wrapping_add"
                            | "wrapping_sub"
                            | "wrapping_mul"
                            | "unchecked_add"
                            | "unchecked_sub"
                            | "unchecked_mul"
                            | "unchecked_shl"
                            | "unchecked_shr"
                            | "disjoint_bitor"
                            | "rotate_left"
                            | "rotate_right"
                    )
                }),
                OpKind::Copy(_) | OpKind::Move(_) => true,
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    ..
                } => true,
                _ => false,
            };
            if eligible {
                set[result] = true;
                has_any = true;
            }
        }
    }
    if !has_any {
        nonneg_i31_elidable_values(func, table, interns, carried_pairs, &mut set);
        return set;
    }

    // Values returned, thrown, or switched on escape to non-bit-rep-only consumers.
    for block in &func.blocks {
        match &block.term {
            mires_jir_ssa::repr::RTerm::Return(Some(v))
            | mires_jir_ssa::repr::RTerm::Throw(Some(v)) => {
                if let Some(slot) = set.get_mut(*v) {
                    *slot = false;
                }
            }
            mires_jir_ssa::repr::RTerm::Switch { scrut, .. } => {
                if let Some(slot) = set.get_mut(*scrut) {
                    *slot = false;
                }
            }
            _ => {}
        }
    }

    loop {
        let mut removed = false;
        for block in &func.blocks {
            // An edge argument can stay `int32_only` iff its destination block parameter is in `set`.
            for (target, args) in block.term.edges() {
                let params = &func.blocks[target].params;
                for (pos, &arg) in args.iter().enumerate() {
                    if !set.get(arg).copied().unwrap_or(false) {
                        continue;
                    }
                    let param_ok = params
                        .get(pos)
                        .is_some_and(|&param| set.get(param).copied().unwrap_or(false));
                    if !param_ok {
                        set[arg] = false;
                        removed = true;
                    }
                }
            }
            for op in block.all_ops() {
                op.kind.for_each_use(|u| {
                    if !set.get(u).copied().unwrap_or(false) {
                        return;
                    }
                    let ok = match &op.kind {
                        OpKind::Binary { op: bin, l, r, ty } => match bin {
                            BinaryOp::BitAnd
                            | BinaryOp::BitOr
                            | BinaryOp::BitXor
                            | BinaryOp::Add
                            | BinaryOp::AddUnchecked
                            | BinaryOp::Sub
                            | BinaryOp::SubUnchecked
                            | BinaryOp::Mul
                            | BinaryOp::MulUnchecked => is_32_num(*ty),
                            BinaryOp::Shl
                            | BinaryOp::ShlUnchecked
                            | BinaryOp::Shr
                            | BinaryOp::ShrUnchecked => {
                                (u != *l || is_32_num(*ty))
                                    && (u != *r || table.int_repr(*ty) == IntRepr::Number)
                            }
                            _ => false,
                        },
                        OpKind::Unary {
                            op: UnaryOp::Not | UnaryOp::Neg,
                            ty,
                            ..
                        } => is_32_num(*ty),
                        OpKind::Cast {
                            kind: CastKind::IntToInt,
                            to,
                            ..
                        } => {
                            if table.int_repr(*to) != IntRepr::Number {
                                false
                            } else if table
                                .int_info(*to)
                                .is_some_and(|(s, bits)| (s && bits <= 32) || (!s && bits < 32))
                            {
                                true
                            } else if table.int_info(*to) == Some((false, 32)) {
                                op.result
                                    .is_some_and(|res| set.get(res).copied().unwrap_or(false))
                            } else {
                                false
                            }
                        }
                        OpKind::Copy(_) | OpKind::Move(_) => op
                            .result
                            .is_some_and(|res| set.get(res).copied().unwrap_or(false)),
                        OpKind::Intrinsic { name, args, .. } => {
                            interns.str(*name).is_some_and(|iname| {
                                let arg0_ty = args.first().map(|a| func.values[*a].ty);
                                match iname {
                                    "wrapping_add" | "wrapping_sub" | "wrapping_mul"
                                    | "unchecked_add" | "unchecked_sub" | "unchecked_mul"
                                    | "disjoint_bitor" | "rotate_left" | "rotate_right" => {
                                        arg0_ty.is_some_and(is_32_num)
                                    }
                                    "unchecked_shl" | "unchecked_shr" => {
                                        let lhs_ok = args.first() != Some(&u)
                                            || arg0_ty.is_some_and(is_32_num);
                                        let rhs_ok = args.get(1) != Some(&u)
                                            || arg0_ty.is_some_and(|t| {
                                                table.int_repr(t) == IntRepr::Number
                                            });
                                        lhs_ok && rhs_ok
                                    }
                                    _ => false,
                                }
                            })
                        }
                        _ => false,
                    };
                    if !ok {
                        set[u] = false;
                        removed = true;
                    }
                });
            }
        }
        if !removed {
            break;
        }
    }
    nonneg_i31_elidable_values(func, table, interns, carried_pairs, &mut set);
    set
}

/// Unsigned 32-bit (`u32`/`usize`) SSA values provably in `[0, 0x7fff_ffff]` (bit 31 cleared),
/// where signed `Int32` and unsigned `Uint32` representations are bit-identical for EVERY consumer,
/// restricted to ops whose `int32_only` lowering omits `>>> 0` without emitting `| 0`
/// (`BitAnd`/`BitOr`/`BitXor`, lossless `u32`/`usize` casts, `Copy`/`Move`).
fn nonneg_i31_elidable_values(
    func: &Func,
    table: &TypeTable,
    interns: &rcgjs_object::jir::interns::Interns,
    carried_pairs: &BTreeMap<ValueId, CarriedPair>,
    out: &mut IndexVec<ValueId, bool>,
) {
    let n = func.values.len();
    let is_u32_num = |ty: TypeId| {
        table.int_repr(ty) == IntRepr::Number && table.int_info(ty) == Some((false, 32))
    };
    let mut const_u32: IndexVec<ValueId, Option<u32>> = IndexVec::from_elem(None, n);
    let mut nonneg_i31: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n);
    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(result) = op.result else { continue };
            if let OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Scalar { bits, .. }) =
                &op.kind
            {
                let ty = func.values[result].ty;
                if table.int_repr(ty) == IntRepr::Number {
                    if let Some((false, width)) = table.int_info(ty) {
                        let v = if width < 32 {
                            (*bits as u32) & ((1u32 << width) - 1)
                        } else {
                            *bits as u32
                        };
                        const_u32[result] = Some(v);
                        if v <= 0x7fff_ffff {
                            nonneg_i31[result] = true;
                        }
                    }
                }
            }
        }
    }

    loop {
        let mut grew = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(result) = op.result else { continue };
                if nonneg_i31[result] || carried_pairs.contains_key(&result) {
                    continue;
                }
                let result_ty = func.values[result].ty;
                if !is_u32_num(result_ty) {
                    continue;
                }
                let is_i31 = match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        nonneg_i31.get(*src).copied().unwrap_or(false)
                    }
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: src,
                        from,
                        ..
                    } => {
                        value::is_bool(table, *from)
                            || (table.int_repr(*from) == IntRepr::Number
                                && table.int_info(*from).is_some_and(|(s, b)| !s && b < 32))
                            || (is_u32_num(*from) && nonneg_i31.get(*src).copied().unwrap_or(false))
                    }
                    OpKind::Binary { op: bin, l, r, ty } if is_u32_num(*ty) => match bin {
                        BinaryOp::BitAnd => {
                            nonneg_i31.get(*l).copied().unwrap_or(false)
                                || nonneg_i31.get(*r).copied().unwrap_or(false)
                        }
                        BinaryOp::BitOr | BinaryOp::BitXor => {
                            nonneg_i31.get(*l).copied().unwrap_or(false)
                                && nonneg_i31.get(*r).copied().unwrap_or(false)
                        }
                        BinaryOp::Shr | BinaryOp::ShrUnchecked => const_u32
                            .get(*r)
                            .copied()
                            .flatten()
                            .is_some_and(|k| (k & 31) >= 1),
                        BinaryOp::Div => {
                            const_u32.get(*r).copied().flatten().is_some_and(|c| c >= 2)
                        }
                        BinaryOp::Rem => const_u32
                            .get(*r)
                            .copied()
                            .flatten()
                            .is_some_and(|c| (1..=0x8000_0000).contains(&c)),
                        _ => false,
                    },
                    OpKind::Intrinsic { name, .. } => interns.str(*name).is_some_and(|iname| {
                        matches!(
                            iname,
                            "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" | "ctpop"
                        )
                    }),
                    _ => false,
                };
                if is_i31 {
                    nonneg_i31[result] = true;
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }

    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(result) = op.result else { continue };
            if !nonneg_i31[result] {
                continue;
            }
            let omit_wrap_ok = match &op.kind {
                OpKind::Binary {
                    op: BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor,
                    ..
                }
                | OpKind::Copy(_)
                | OpKind::Move(_) => true,
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: src,
                    from,
                    ..
                } => is_u32_num(*from) && nonneg_i31.get(*src).copied().unwrap_or(false),
                _ => false,
            };
            if omit_wrap_ok {
                out[result] = true;
            }
        }
    }
}

struct StrictI32Ctx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: &'a rcgjs_object::jir::interns::Interns,
    defs: &'a IndexVec<ValueId, Option<(u32, u32)>>,
    smi_u32_fields: &'a BTreeSet<(TypeId, u32)>,
    smi_ptr_values: IndexVec<ValueId, bool>,
}

fn is_u32_num(table: &TypeTable, ty: TypeId) -> bool {
    table.int_repr(ty) == IntRepr::Number && table.int_info(ty) == Some((false, 32))
}

fn is_32_num(table: &TypeTable, ty: TypeId) -> bool {
    table.int_repr(ty) == IntRepr::Number && table.int_info(ty).is_some_and(|(_, bits)| bits == 32)
}

impl StrictI32Ctx<'_> {
    fn is_const_u32(&self, v: ValueId) -> bool {
        if !is_u32_num(self.table, self.func.values[v].ty) {
            return false;
        }
        let Some((bi, oi)) = self.defs.get(v).copied().flatten() else {
            return false;
        };
        self.func.blocks[mires_jir_ssa::repr::RBlockId(bi)]
            .op(oi as usize)
            .is_some_and(|op| {
                matches!(
                    op.kind,
                    OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Scalar { .. })
                )
            })
    }
}

/// Collects `BorrowView`/`RawView` pointers targeting `smi_u32_fields` and the initial candidate
/// `u32` SSA values (field reads, derefs of those views, `Copy`/`Move`, and non-entry block
/// parameters), pruning values that escape via returns, throws, or multi-target switches.
///
/// Returns `None` when no `smi_u32_fields` read occurs anywhere in `func`.
fn collect_smi_field_sources(
    func: &Func,
    table: &TypeTable,
    carried_pairs: &BTreeMap<ValueId, CarriedPair>,
    smi_u32_fields: &BTreeSet<(TypeId, u32)>,
) -> Option<(IndexVec<ValueId, bool>, IndexVec<ValueId, bool>)> {
    let n = func.values.len();
    let mut smi_ptr_values = IndexVec::from_elem(false, n);
    for block in &func.blocks {
        for op in block.all_ops() {
            let (
                Some(res),
                OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. },
            ) = (op.result, &op.kind)
            else {
                continue;
            };
            if let Some(pair) =
                crate::analysis::heap::view_final_struct_field(func, table, root, path)
            {
                if smi_u32_fields.contains(&pair) {
                    smi_ptr_values[res] = true;
                }
            }
        }
    }

    let mut set = IndexVec::from_elem(false, n);
    let mut saw_field_read = false;
    for (block_id, block) in func.blocks.iter_enumerated() {
        if block_id.0 > 0 {
            for &param in &block.params {
                if !carried_pairs.contains_key(&param) && is_u32_num(table, func.values[param].ty) {
                    set[param] = true;
                }
            }
        }
        for op in block.all_ops() {
            let Some(result) = op.result else { continue };
            if carried_pairs.contains_key(&result) || !is_u32_num(table, func.values[result].ty) {
                continue;
            }
            match &op.kind {
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } => {
                    let base_ty = table.peeled(func.values[*base].ty);
                    if smi_u32_fields.contains(&(base_ty, *field)) {
                        set[result] = true;
                        saw_field_read = true;
                    }
                }
                OpKind::Deref(ptr) if smi_ptr_values.get(*ptr).copied().unwrap_or(false) => {
                    set[result] = true;
                    saw_field_read = true;
                }
                OpKind::Copy(_) | OpKind::Move(_) => {
                    set[result] = true;
                }
                _ => {}
            }
        }
    }
    if !saw_field_read {
        return None;
    }

    for block in &func.blocks {
        match &block.term {
            mires_jir_ssa::repr::RTerm::Return(Some(v))
            | mires_jir_ssa::repr::RTerm::Throw(Some(v)) => {
                if let Some(slot) = set.get_mut(*v) {
                    *slot = false;
                }
            }
            // Allow single-target equality branches (`if z === 4294967295` -> `if z === -1`);
            // multi-target switches may fold into range tests (`Test::Lt`/`InRange`).
            mires_jir_ssa::repr::RTerm::Switch { scrut, cases, .. } if cases.len() != 1 => {
                if let Some(slot) = set.get_mut(*scrut) {
                    *slot = false;
                }
            }
            _ => {}
        }
    }

    Some((smi_ptr_values, set))
}

/// Prunes non-entry block parameters whose incoming edges are not all strictly signed `Int32`,
/// and `Copy`/`Move` results whose source left `set`.
fn prune_strict_i32_producers(
    func: &Func,
    incoming: &[Vec<&[ValueId]>],
    set: &mut IndexVec<ValueId, bool>,
) -> bool {
    let mut removed = false;
    for (block_id, block) in func.blocks.iter_enumerated() {
        if block_id.0 > 0 {
            let preds = &incoming[block_id.0 as usize];
            for (pos, &param) in block.params.iter().enumerate() {
                if !set.get(param).copied().unwrap_or(false) {
                    continue;
                }
                let all_strict = !preds.is_empty()
                    && preds.iter().all(|args| {
                        args.get(pos)
                            .is_some_and(|&arg| set.get(arg).copied().unwrap_or(false))
                    });
                if !all_strict {
                    set[param] = false;
                    removed = true;
                }
            }
        }
        for op in block.all_ops() {
            if let (Some(result), OpKind::Copy(src) | OpKind::Move(src)) = (op.result, &op.kind) {
                if set.get(result).copied().unwrap_or(false)
                    && !set.get(*src).copied().unwrap_or(false)
                {
                    set[result] = false;
                    removed = true;
                }
            }
        }
    }
    removed
}

/// Whether `op`'s use of `u` operates soundly on a strictly normalized signed `Int32`.
fn strict_i32_op_consumer_ok(
    ctx: &StrictI32Ctx<'_>,
    op: &mires_jir_ssa::repr::Op,
    u: ValueId,
    set: &IndexVec<ValueId, bool>,
) -> bool {
    let table = ctx.table;
    let in_set = |v: ValueId| set.get(v).copied().unwrap_or(false);
    match &op.kind {
        OpKind::Copy(_) | OpKind::Move(_) => op.result.is_some_and(in_set),
        OpKind::Binary { op: bin, l, r, ty } => match bin {
            BinaryOp::Eq | BinaryOp::Ne => {
                is_u32_num(table, *ty)
                    && ((in_set(*l) && in_set(*r))
                        || (in_set(*l) && ctx.is_const_u32(*r))
                        || (in_set(*r) && ctx.is_const_u32(*l)))
            }
            BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
            | BinaryOp::Add
            | BinaryOp::AddUnchecked
            | BinaryOp::Sub
            | BinaryOp::SubUnchecked
            | BinaryOp::Mul
            | BinaryOp::MulUnchecked => is_32_num(table, *ty),
            BinaryOp::Shl | BinaryOp::ShlUnchecked | BinaryOp::Shr | BinaryOp::ShrUnchecked => {
                (u != *l || is_32_num(table, *ty))
                    && (u != *r || table.int_repr(*ty) == IntRepr::Number)
            }
            _ => false,
        },
        OpKind::Unary {
            op: UnaryOp::Not | UnaryOp::Neg,
            ty,
            ..
        } => is_32_num(table, *ty),
        OpKind::Cast {
            kind: CastKind::IntToInt,
            to,
            ..
        } => table.int_repr(*to) == IntRepr::Number && table.int_info(*to).is_some(),
        OpKind::Aggregate {
            ty,
            variant: 0,
            active_field: None,
            fields,
        } => {
            let st = table.peeled(*ty);
            fields
                .iter()
                .enumerate()
                .all(|(fi, f)| *f != u || ctx.smi_u32_fields.contains(&(st, fi as u32)))
        }
        OpKind::SetField {
            base,
            variant: None,
            field,
            v,
        } => {
            *v == u
                && *base != u
                && ctx
                    .smi_u32_fields
                    .contains(&(table.peeled(ctx.func.values[*base].ty), *field))
        }
        OpKind::StoreThrough { ptr, v } => {
            *v == u && *ptr != u && ctx.smi_ptr_values.get(*ptr).copied().unwrap_or(false)
        }
        OpKind::Intrinsic { name, args, .. } => ctx.interns.str(*name).is_some_and(|iname| {
            let arg0_ty = args.first().map(|a| ctx.func.values[*a].ty);
            match iname {
                "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "unchecked_add"
                | "unchecked_sub" | "unchecked_mul" | "disjoint_bitor" | "rotate_left"
                | "rotate_right" => arg0_ty.is_some_and(|t| is_32_num(table, t)),
                "unchecked_shl" | "unchecked_shr" => {
                    let lhs_ok =
                        args.first() != Some(&u) || arg0_ty.is_some_and(|t| is_32_num(table, t));
                    let rhs_ok = args.get(1) != Some(&u)
                        || arg0_ty.is_some_and(|t| table.int_repr(t) == IntRepr::Number);
                    lhs_ok && rhs_ok
                }
                _ => false,
            }
        }),
        _ => false,
    }
}

/// Prunes any value in `set` that flows into a branch parameter or op consumer requiring unsigned
/// `Uint32` representation rather than strictly signed `Int32`.
fn prune_strict_i32_consumers(ctx: &StrictI32Ctx<'_>, set: &mut IndexVec<ValueId, bool>) -> bool {
    let mut removed = false;
    for block in &ctx.func.blocks {
        for (target, args) in block.term.edges() {
            let params = &ctx.func.blocks[target].params;
            for (pos, &arg) in args.iter().enumerate() {
                if !set.get(arg).copied().unwrap_or(false) {
                    continue;
                }
                if !params
                    .get(pos)
                    .is_some_and(|&p| set.get(p).copied().unwrap_or(false))
                {
                    set[arg] = false;
                    removed = true;
                }
            }
        }
        for op in block.all_ops() {
            op.kind.for_each_use(|u| {
                if !set.get(u).copied().unwrap_or(false) {
                    return;
                }
                if !strict_i32_op_consumer_ok(ctx, op, u, set) {
                    set[u] = false;
                    removed = true;
                }
            });
        }
    }
    removed
}

/// Runs the greatest-fixpoint refinement over producer and consumer constraints until convergence.
fn solve_strict_i32_fixpoint(ctx: &StrictI32Ctx<'_>, set: &mut IndexVec<ValueId, bool>) {
    let mut incoming: Vec<Vec<&[ValueId]>> = vec![Vec::new(); ctx.func.blocks.len()];
    for block in &ctx.func.blocks {
        for (target, args) in block.term.edges() {
            if let Some(slot) = incoming.get_mut(target.0 as usize) {
                slot.push(args);
            }
        }
    }
    loop {
        let removed_producers = prune_strict_i32_producers(ctx.func, &incoming, set);
        let removed_consumers = prune_strict_i32_consumers(ctx, set);
        if !removed_producers && !removed_consumers {
            break;
        }
    }
}

/// Unsigned 32-bit (`u32`) SSA values produced by reading a `smi_u32_fields` struct field (or
/// `Copy`/`Move`/all-strict-incoming `BlockParam` of one) whose consumers all operate soundly on
/// strictly normalized signed `Int32` (`-2^31..=2^31-1`).
pub(super) fn strict_i32_u32_values(
    func: &Func,
    table: &TypeTable,
    interns: &rcgjs_object::jir::interns::Interns,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    carried_pairs: &BTreeMap<ValueId, CarriedPair>,
    smi_u32_fields: &BTreeSet<(TypeId, u32)>,
) -> IndexVec<ValueId, bool> {
    if smi_u32_fields.is_empty() || func.values.is_empty() {
        return IndexVec::new();
    }
    let Some((smi_ptr_values, mut set)) =
        collect_smi_field_sources(func, table, carried_pairs, smi_u32_fields)
    else {
        return IndexVec::new();
    };
    let ctx = StrictI32Ctx {
        func,
        table,
        interns,
        defs,
        smi_u32_fields,
        smi_ptr_values,
    };
    solve_strict_i32_fixpoint(&ctx, &mut set);
    set
}

/// Normalization mode for unsigned 32-bit (`u32`/`usize`) binary operation results.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum U32Norm {
    /// Canonical unsigned 32-bit normalization (`>>> 0`).
    #[default]
    Unsigned,
    /// Consumers only observe the low 32 bits (`| 0` suffices instead of `>>> 0`).
    Int32Only,
    /// Value is proven non-negative in `[0, i32::MAX]`: signed `| 0` is bit-identical to `>>> 0`
    /// and unsigned right shifts (`>>>`) need no outer wrap at all.
    SmiI31,
}

impl U32Norm {
    /// Projects `(int32_only, smi_i31)` onto its algebraic [`U32Norm`] (`SmiI31` dominates
    /// `Int32Only` for binary ops).
    #[must_use]
    pub const fn from_flags(int32_only: bool, smi_i31: bool) -> Self {
        if smi_i31 {
            Self::SmiI31
        } else if int32_only {
            Self::Int32Only
        } else {
            Self::Unsigned
        }
    }

    /// Returns `true` when signed `| 0` normalization can replace `>>> 0`.
    #[must_use]
    pub const fn uses_i32_wrap(self) -> bool {
        matches!(self, Self::Int32Only | Self::SmiI31)
    }

    /// Returns `true` when an unsigned right shift (`lhs >>> k`) needs no outer wrap.
    #[must_use]
    pub const fn omits_shr_wrap(self) -> bool {
        matches!(self, Self::SmiI31)
    }
}

/// Operands and types for lowering a binary rvalue ([`JsCx::binary`]).
pub struct BinaryArgs {
    pub op: BinaryOp,
    pub ty: TypeId,
    pub rhs_ty: TypeId,
    pub result_ty: TypeId,
    pub lhs: Expr,
    pub rhs: Expr,
    pub norm: U32Norm,
}

impl<'a> JsCx<'a> {
    /// `l op r` at operand type `ty` (`rvalue.rs::codegen_rvalue`, `BinaryOp` arm).
    pub fn binary(&mut self, args: BinaryArgs) -> Res<Expr> {
        match args.op {
            BinaryOp::Cmp => self.three_way(args.ty, args.result_ty, args.lhs, args.rhs),
            BinaryOp::AddWithOverflow | BinaryOp::SubWithOverflow | BinaryOp::MulWithOverflow => {
                self.with_overflow(args.op, args.ty, args.lhs, args.rhs)
            }
            _ => self.binop(args),
        }
    }

    fn ordering_variants(&self, ordering_ty: TypeId) -> Res<(Expr, Expr, Expr)> {
        let table = self.table;
        let variants = value::enum_variants(table, ordering_ty);
        let variant = |wanted: &str| -> Option<Expr> {
            let index = variants
                .iter()
                .position(|variant| value::variant_name(self.interns, variant) == wanted)?;
            value::enum_value(table, self.interns, ordering_ty, index as u32, Vec::new())
        };
        let (Some(less), Some(equal), Some(greater)) =
            (variant("Less"), variant("Equal"), variant("Greater"))
        else {
            return Err(decline(
                OpClass::Rvalue,
                "Cmp returned a type that is not `Ordering`",
            ));
        };
        Ok((less, equal, greater))
    }

    /// `BinOp::Cmp` (`rvalue.rs::codegen_three_way`).
    fn three_way(
        &self,
        operand_ty: TypeId,
        ordering_ty: TypeId,
        lhs: Expr,
        rhs: Expr,
    ) -> Res<Expr> {
        let table = self.table;
        if table.int_info(operand_ty).is_none()
            && !value::is_bool(table, operand_ty)
            && !value::is_char(table, operand_ty)
        {
            return Err(decline(OpClass::Rvalue, "Cmp on a non-integer operand"));
        }
        let (less, equal, greater) = self.ordering_variants(ordering_ty)?;
        Ok(mires_jsast::evaluation::three_way(
            lhs, rhs, less, equal, greater,
        ))
    }

    fn i64_shift_amount(&mut self, rhs: ValueId) -> Res<Expr> {
        let rhs_ty = self.ty_of(rhs)?;
        if self.is_i64_ty(rhs_ty) {
            return Ok(self.pair_of(rhs)?.0);
        }
        let expr = self.expr_of(rhs)?;
        if self.table.int_repr(rhs_ty) == IntRepr::BigInt {
            Ok(jsast::to_number(jsast::bigint_mask(false, 32, expr)))
        } else {
            Ok(expr)
        }
    }

    /// Lowers a 64-bit integer `Binary` op whose result is itself an `i64`/`u64` pair.
    pub(super) fn i64_binary_pair_stmts(
        &mut self,
        stmts: &mut Vec<Stmt>,
        op: BinaryOp,
        ty: TypeId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Res<(Expr, Expr)> {
        let Some(signed) = super::i64_pair::i64_signedness(self.table, ty) else {
            return Err(decline(
                OpClass::Rvalue,
                format!("64-bit pair `{op:?}` on a non-i64 operand"),
            ));
        };
        let a = self.pair_of(lhs)?;
        Ok(match op {
            BinaryOp::Add | BinaryOp::AddUnchecked => {
                let b = self.pair_of(rhs)?;
                super::i64_pair::add_pair(self, stmts, a, b)
            }
            BinaryOp::Sub | BinaryOp::SubUnchecked => {
                let b = self.pair_of(rhs)?;
                super::i64_pair::sub_pair(self, stmts, a, b)
            }
            BinaryOp::Mul | BinaryOp::MulUnchecked => {
                let b = self.pair_of(rhs)?;
                super::i64_pair::mul_pair(self, stmts, a, b)
            }
            BinaryOp::Div => {
                let b = self.pair_of(rhs)?;
                super::i64_pair::div_rem_pair(self, stmts, signed, false, a, b)
            }
            BinaryOp::Rem => {
                let b = self.pair_of(rhs)?;
                super::i64_pair::div_rem_pair(self, stmts, signed, true, a, b)
            }
            BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
                let b = self.pair_of(rhs)?;
                let js_op = match op {
                    BinaryOp::BitAnd => JsBinOp::BitAnd,
                    BinaryOp::BitOr => JsBinOp::BitOr,
                    _ => JsBinOp::BitXor,
                };
                super::i64_pair::bitwise_pair(js_op, a, b)
            }
            BinaryOp::Shl | BinaryOp::ShlUnchecked => {
                let amt = self.i64_shift_amount(rhs)?;
                super::i64_pair::shl_pair(self, stmts, a, amt)
            }
            BinaryOp::Shr | BinaryOp::ShrUnchecked => {
                let amt = self.i64_shift_amount(rhs)?;
                super::i64_pair::shr_pair(self, stmts, signed, a, amt)
            }
            _ => {
                return Err(decline(
                    OpClass::Rvalue,
                    format!("`{op:?}` on an `i64`/`u64` operand"),
                ))
            }
        })
    }

    /// Lowers a `Binary` op with 64-bit integer operands whose result is NOT a 64-bit pair
    /// (comparisons, three-way `Cmp`, or an escaped `*WithOverflow` tuple).
    pub(super) fn i64_binary_expr_stmts(
        &mut self,
        stmts: &mut Vec<Stmt>,
        op: BinaryOp,
        ty: TypeId,
        result_ty: TypeId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Res<Expr> {
        let Some(signed) = super::i64_pair::i64_signedness(self.table, ty) else {
            return Err(decline(
                OpClass::Rvalue,
                format!("64-bit `{op:?}` on a non-i64 operand"),
            ));
        };
        let a = self.pair_of(lhs)?;
        let b = self.pair_of(rhs)?;
        match op {
            BinaryOp::Cmp => {
                let (less, equal, greater) = self.ordering_variants(result_ty)?;
                Ok(super::i64_pair::three_way_ordering(
                    self,
                    stmts,
                    signed,
                    a,
                    b,
                    [less, equal, greater],
                ))
            }
            BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge => Ok(super::i64_pair::cmp_pair(self, stmts, op, signed, a, b)),
            BinaryOp::AddWithOverflow | BinaryOp::SubWithOverflow | BinaryOp::MulWithOverflow => {
                let (lo, hi, ovf) =
                    super::i64_pair::with_overflow_pair(self, stmts, op, signed, a, b);
                let lo = super::i64_pair::materialize(self, stmts, lo);
                let hi = super::i64_pair::materialize(self, stmts, hi);
                Ok(jsast::array(vec![
                    super::i64_pair::pack_bigint(signed, lo, hi),
                    ovf,
                ]))
            }
            _ => Err(decline(
                OpClass::Rvalue,
                format!("`{op:?}` on an `i64`/`u64` operand"),
            )),
        }
    }

    /// Lowers a 64-bit integer `Unary` op (`Not` or `Neg`).
    pub(super) fn i64_unary_pair_stmts(
        &mut self,
        stmts: &mut Vec<Stmt>,
        op: UnaryOp,
        operand: ValueId,
    ) -> Res<(Expr, Expr)> {
        let a = self.pair_of(operand)?;
        match op {
            UnaryOp::Not => Ok(super::i64_pair::bit_not_pair(a)),
            UnaryOp::Neg => Ok(super::i64_pair::neg_pair(self, stmts, a)),
            UnaryOp::PtrMetadata => Err(decline(
                OpClass::Rvalue,
                "`PtrMetadata` producing a 64-bit integer",
            )),
        }
    }

    /// `AddWithOverflow` and its siblings as a real pair (`rvalue.rs::codegen_with_overflow`): the
    /// array `[$u = mask($t = l op r), $u !== $t]`.
    ///
    /// An rvalue has no statement position, so the exact result is bound by an assignment to a
    /// hoisted temporary inside the first element (`ptr.rs::reread`'s idiom) and read back by the
    /// second; array elements evaluate left to right, and that is all the sequencing it needs —
    /// no closure. A 32 bit product is not exact in a double, so its wrapped half is
    /// `Math.imul` over the operands, and only the flag compares against the rounded product: a
    /// product outside the type's range rounds to a double outside it too, never to a value
    /// inside.
    fn with_overflow(&mut self, op: BinaryOp, ty: TypeId, lhs: Expr, rhs: Expr) -> Res<Expr> {
        let (Some((signed, bits)), Some(js_op)) = (self.table.int_info(ty), overflow_operator(op))
        else {
            return Err(decline(
                OpClass::Rvalue,
                "overflowing arithmetic on a non-integer",
            ));
        };
        let repr = self.table.int_repr(ty);
        let (wrapped, exact) = if product_32(self.table, op, ty) {
            self.product_32_halves(lhs, rhs)
        } else {
            let exact_name = self.alloc_temp();
            (
                jsast::assign(
                    jsast::AssignTarget::ident(exact_name.clone()),
                    jsast::binary(js_op, lhs, rhs),
                ),
                jsast::id(exact_name),
            )
        };
        let bound_name = self.alloc_temp();
        Ok(jsast::array(vec![
            jsast::assign(
                jsast::AssignTarget::ident(bound_name.clone()),
                mask(repr, signed, bits, wrapped),
            ),
            jsast::binary(JsBinOp::StrictNe, jsast::id(bound_name), exact),
        ]))
    }

    /// A 32 bit product over operands evaluated once each: `Math.imul(l, r)`, the product modulo
    /// 2^32 that the wrapped half masks, and the rounded `l * r` only the flag compares against.
    fn product_32_halves(&mut self, lhs: Expr, rhs: Expr) -> (Expr, Expr) {
        let (lhs, lhs_again) = self.read_twice(lhs);
        let (rhs, rhs_again) = self.read_twice(rhs);
        (
            jsast::imul(lhs, rhs),
            jsast::binary(JsBinOp::Mul, lhs_again, rhs_again),
        )
    }

    /// The value of the overflow op at the root of a carried pair family
    /// ([`carried_overflow_pairs`]): the exact `l op r`, with no wrap and no pair around it, or
    /// the one half of a 32 bit product that is read.
    pub(super) fn carried_pair_value(
        &mut self,
        carrier: PairCarrier,
        op: BinaryOp,
        ty: TypeId,
        lhs: Expr,
        rhs: Expr,
    ) -> Res<Expr> {
        let (Some((signed, bits)), Some(js_op)) = (self.table.int_info(ty), overflow_operator(op))
        else {
            return Err(decline(
                OpClass::Rvalue,
                "overflowing arithmetic on a non-integer",
            ));
        };
        let repr = self.table.int_repr(ty);
        Ok(match carrier {
            PairCarrier::Exact => jsast::binary(js_op, lhs, rhs),
            PairCarrier::Wrapped => mask(repr, signed, bits, jsast::imul(lhs, rhs)),
            PairCarrier::Overflowed => {
                let (wrapped, rounded) = self.product_32_halves(lhs, rhs);
                jsast::binary(
                    JsBinOp::StrictNe,
                    mask(repr, signed, bits, wrapped),
                    rounded,
                )
            }
        })
    }

    /// Field `field` of the carried pair `base` ([`carried_overflow_pairs`]): read off the exact
    /// result `x` — the wrapped `mask(x)` or the flag `mask(x) !== x` — or, for a 32 bit product,
    /// the half the value already is.
    pub(super) fn carried_pair_field(
        &mut self,
        pair: CarriedPair,
        base: ValueId,
        field: u32,
    ) -> Res<Expr> {
        let value = self.expr_of(base)?;
        match (pair.carrier, field) {
            (PairCarrier::Wrapped, 0) | (PairCarrier::Overflowed, 1) => return Ok(value),
            (PairCarrier::Exact, 0 | 1) => {}
            _ => {
                return Err(decline(
                    OpClass::Rvalue,
                    "a carried overflow pair read through a half it does not carry",
                ))
            }
        }
        let ty = match self.def_of(pair.root).map(|def| &def.kind) {
            Some(OpKind::Binary { ty, .. }) => *ty,
            _ => {
                return Err(decline(
                    OpClass::Rvalue,
                    "a carried overflow pair that no `Binary` op defines",
                ))
            }
        };
        let Some((signed, bits)) = self.table.int_info(ty) else {
            return Err(decline(
                OpClass::Rvalue,
                "overflowing arithmetic on a non-integer",
            ));
        };
        let repr = self.table.int_repr(ty);
        Ok(match field {
            0 => mask(repr, signed, bits, value),
            _ => {
                let (exact, again) = self.read_twice(value);
                jsast::binary(JsBinOp::StrictNe, mask(repr, signed, bits, exact), again)
            }
        })
    }

    /// `value` read twice, evaluated once: itself when it is a name or a literal, otherwise an
    /// assignment to a hoisted temporary for the first read and the temporary for the second.
    fn read_twice(&mut self, value: Expr) -> (Expr, Expr) {
        if matches!(
            value,
            Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_) | Expr::BigInt(_)
        ) {
            return (value.clone(), value);
        }
        let name = self.alloc_temp();
        (
            jsast::assign(jsast::AssignTarget::ident(name.clone()), value),
            jsast::id(name),
        )
    }

    /// Every other binary operator (`rvalue.rs::codegen_binop`).
    fn binop(&mut self, args: BinaryArgs) -> Res<Expr> {
        let BinaryArgs {
            op,
            ty,
            rhs_ty,
            lhs,
            rhs,
            norm,
            ..
        } = args;
        let table = self.table;
        let compare = |js_op: JsBinOp| jsast::binary(js_op, lhs.clone(), rhs.clone());

        if value::is_pointer(table, ty) {
            return self.pointer_binop(op, ty, lhs, rhs);
        }

        match op {
            BinaryOp::Eq | BinaryOp::Ne if !value::compares_by_value(table, ty) => {
                return Err(decline(
                    OpClass::Rvalue,
                    format!("`{op:?}` on an operand that does not compare by value"),
                ));
            }
            BinaryOp::Eq => {
                if let Some(check) = super::ptr::simplify_addr_zero_eq(&lhs, &rhs) {
                    return Ok(check);
                }
                return Ok(compare(JsBinOp::StrictEq));
            }
            BinaryOp::Ne => {
                if let Some(check) = super::ptr::simplify_addr_zero_eq(&lhs, &rhs) {
                    return Ok(jsast::not(check));
                }
                return Ok(compare(JsBinOp::StrictNe));
            }
            BinaryOp::Lt => return Ok(compare(JsBinOp::Lt)),
            BinaryOp::Le => return Ok(compare(JsBinOp::Le)),
            BinaryOp::Gt => return Ok(compare(JsBinOp::Gt)),
            BinaryOp::Ge => return Ok(compare(JsBinOp::Ge)),
            _ => {}
        }

        if value::is_bool(table, ty) {
            return match op {
                BinaryOp::BitAnd => Ok(mires_jsast::evaluation::eager_boolean(
                    JsBinOp::BitAnd,
                    lhs,
                    rhs,
                )),
                BinaryOp::BitOr => Ok(mires_jsast::evaluation::eager_boolean(
                    JsBinOp::BitOr,
                    lhs,
                    rhs,
                )),
                BinaryOp::BitXor => Ok(jsast::binary(JsBinOp::StrictNe, lhs, rhs)),
                _ => Err(decline(OpClass::Rvalue, format!("`{op:?}` on `bool`"))),
            };
        }

        if let Some(bits) = value::float_bits(table, ty) {
            let round = |value: Expr| {
                if bits == 32 {
                    jsast::fround(value)
                } else {
                    value
                }
            };
            return match op {
                BinaryOp::Add => Ok(round(jsast::binary(JsBinOp::Add, lhs, rhs))),
                BinaryOp::Sub => Ok(round(jsast::binary(JsBinOp::Sub, lhs, rhs))),
                BinaryOp::Mul => Ok(round(jsast::binary(JsBinOp::Mul, lhs, rhs))),
                BinaryOp::Div => Ok(round(jsast::binary(JsBinOp::Div, lhs, rhs))),
                BinaryOp::Rem => Ok(round(jsast::binary(JsBinOp::Rem, lhs, rhs))),
                _ => Err(decline(OpClass::Rvalue, format!("`{op:?}` on a float"))),
            };
        }

        let Some((signed, bits)) = table.int_info(ty) else {
            return Err(decline(
                OpClass::Rvalue,
                format!("`{op:?}` on an operand that is not an integer, float, bool or pointer"),
            ));
        };
        let repr = table.int_repr(ty);
        let mask_signed =
            if norm.uses_i32_wrap() && repr == IntRepr::Number && !signed && bits == 32 {
                true
            } else {
                signed
            };
        let mask = |value: Expr| mask(repr, mask_signed, bits, value);
        let strip32 = |e: Expr| {
            if repr == IntRepr::Number && bits <= 32 {
                value::strip_32bit_wrap(e)
            } else {
                e
            }
        };
        let shift_amount = |rhs: Expr| {
            let amount = match (repr, table.int_repr(rhs_ty)) {
                (IntRepr::BigInt, IntRepr::Number) => {
                    if self.opts.is_optimized() {
                        if let Some(integer) = crate::lower::bigint::integer_literal(&rhs) {
                            return jsast::bigint((integer as u128) & u128::from(bits - 1));
                        }
                    }
                    self.to_bigint(rhs)
                }
                (IntRepr::BigInt, IntRepr::BigInt) => {
                    if self.opts.is_optimized() {
                        if let Expr::BigInt(ref digits) = rhs {
                            if let Ok(integer) = digits.parse::<i128>() {
                                return jsast::bigint((integer as u128) & u128::from(bits - 1));
                            }
                        }
                    }
                    rhs
                }
                (IntRepr::Number, IntRepr::BigInt) => {
                    jsast::to_number(jsast::bigint_mask(false, 32, rhs))
                }
                _ => rhs,
            };
            match repr {
                IntRepr::BigInt => jsast::binary(JsBinOp::BitAnd, amount, jsast::bigint(bits - 1)),
                IntRepr::Number if bits == 32 => value::strip_32bit_wrap(amount),
                IntRepr::Number => jsast::binary(
                    JsBinOp::BitAnd,
                    value::strip_32bit_wrap(amount),
                    jsast::num((bits - 1) as f64),
                ),
            }
        };

        Ok(match op {
            BinaryOp::Add | BinaryOp::AddUnchecked => mask(jsast::binary(JsBinOp::Add, lhs, rhs)),
            BinaryOp::Sub | BinaryOp::SubUnchecked => mask(jsast::binary(JsBinOp::Sub, lhs, rhs)),
            BinaryOp::Mul | BinaryOp::MulUnchecked => {
                let product = if repr == IntRepr::Number && bits == 32 {
                    jsast::imul(strip32(lhs), strip32(rhs))
                } else {
                    jsast::binary(JsBinOp::Mul, lhs, rhs)
                };
                mask(product)
            }
            BinaryOp::Div => {
                if repr == IntRepr::Number && !signed && bits <= 32 {
                    if let Some(c) = self.const_u32_expr(&rhs, bits) {
                        if c == 1 {
                            return Ok(lhs);
                        }
                        if c >= 2 && c.is_power_of_two() {
                            return Ok(jsast::binary(
                                JsBinOp::UShr,
                                strip32(lhs),
                                jsast::num(f64::from(c.trailing_zeros())),
                            ));
                        }
                        if bits == 8 && (3..=255).contains(&c) {
                            // Exact Granlund-Montgomery reciprocal for all x in 0..=255, c in 3..=255:
                            // m = ceil(65536 / c); (x * m) >>> 16 === floor(x / c) in pure Smi.
                            let m = 65_536u32.div_ceil(c);
                            return Ok(jsast::binary(
                                JsBinOp::UShr,
                                jsast::binary(JsBinOp::Mul, lhs, jsast::num(f64::from(m))),
                                jsast::num(16.0),
                            ));
                        }
                    }
                }
                mask(jsast::binary(JsBinOp::Div, lhs, rhs))
            }
            BinaryOp::Rem => {
                if repr == IntRepr::Number && !signed && bits <= 32 {
                    if let Some(c) = self.const_u32_expr(&rhs, bits) {
                        if c == 1 && !super::ast_util::expr_has_side_effect(&lhs) {
                            return Ok(jsast::num(0.0));
                        }
                        if c >= 2 && c.is_power_of_two() {
                            if let Some(align_rem) =
                                super::ptr::simplify_addr_align_mask(&lhs, c - 1)
                            {
                                return Ok(align_rem);
                            }
                            return Ok(jsast::binary(
                                JsBinOp::BitAnd,
                                strip32(lhs),
                                jsast::num(f64::from(c - 1)),
                            ));
                        }
                        if bits == 8 && (3..=255).contains(&c) && matches!(lhs, Expr::Ident(_)) {
                            let m = 65_536u32.div_ceil(c);
                            let q = jsast::binary(
                                JsBinOp::UShr,
                                jsast::binary(JsBinOp::Mul, lhs.clone(), jsast::num(f64::from(m))),
                                jsast::num(16.0),
                            );
                            return Ok(jsast::binary(
                                JsBinOp::Sub,
                                lhs,
                                jsast::binary(JsBinOp::Mul, q, jsast::num(f64::from(c))),
                            ));
                        }
                    }
                }
                mask(jsast::binary(JsBinOp::Rem, lhs, rhs))
            }
            BinaryOp::BitAnd => {
                if repr == IntRepr::Number && bits <= 32 {
                    if let Some(c) = self.const_u32_expr(&rhs, bits) {
                        if let Some(align_rem) = super::ptr::simplify_addr_align_mask(&lhs, c) {
                            return Ok(align_rem);
                        }
                    }
                    if let Some(c) = self.const_u32_expr(&lhs, bits) {
                        if let Some(align_rem) = super::ptr::simplify_addr_align_mask(&rhs, c) {
                            return Ok(align_rem);
                        }
                    }
                }
                mask(jsast::binary(JsBinOp::BitAnd, strip32(lhs), strip32(rhs)))
            }
            BinaryOp::BitOr => mask(jsast::binary(JsBinOp::BitOr, strip32(lhs), strip32(rhs))),
            BinaryOp::BitXor => mask(jsast::binary(JsBinOp::BitXor, strip32(lhs), strip32(rhs))),
            BinaryOp::Shl | BinaryOp::ShlUnchecked => {
                mask(jsast::binary(JsBinOp::Shl, strip32(lhs), shift_amount(rhs)))
            }
            BinaryOp::Shr | BinaryOp::ShrUnchecked => {
                let js_op = if signed || repr == IntRepr::BigInt {
                    JsBinOp::Shr
                } else {
                    JsBinOp::UShr
                };
                let lhs = if repr == IntRepr::Number && bits == 32 {
                    value::strip_32bit_wrap(lhs)
                } else {
                    lhs
                };
                let shifted = jsast::binary(js_op, lhs, shift_amount(rhs));
                // Every unsigned BigInt value is already normalized to `[0, 2^bits)` and the
                // masked shift amount is non-negative, so `lhs >> k` remains in `[0, 2^bits)`
                // without an outer `BigInt.asUintN(bits, ...)`. Likewise, an unsigned 32-bit
                // `lhs >>> shift` proven in `[0, i32::MAX]` needs neither `>>> 0` nor `| 0`.
                if (repr == IntRepr::Number && !signed && bits == 32 && norm.omits_shr_wrap())
                    || (self.opts.is_optimized() && repr == IntRepr::BigInt && !signed)
                {
                    shifted
                } else {
                    mask(shifted)
                }
            }
            _ => {
                return Err(decline(
                    OpClass::Rvalue,
                    format!("`{op:?}` on an integer operand"),
                ))
            }
        })
    }

    /// Binary operators on pointer operands (`Offset`, equality, relational comparisons).
    fn pointer_binop(&mut self, op: BinaryOp, ty: TypeId, lhs: Expr, rhs: Expr) -> Res<Expr> {
        let pointee = value::pointee_of(self.table, ty).unwrap_or(ty);
        let ptr_op = |js_op: JsBinOp| self.ptr_cmp(ty, js_op, lhs.clone(), rhs.clone());
        match op {
            BinaryOp::Offset => Ok(self.ptr_add(pointee, lhs, rhs)),
            BinaryOp::Eq => Ok(self.ptr_eq(ty, lhs, rhs)),
            BinaryOp::Ne => Ok(jsast::not(self.ptr_eq(ty, lhs, rhs))),
            BinaryOp::Lt => Ok(ptr_op(JsBinOp::Lt)),
            BinaryOp::Le => Ok(ptr_op(JsBinOp::Le)),
            BinaryOp::Gt => Ok(ptr_op(JsBinOp::Gt)),
            BinaryOp::Ge => Ok(ptr_op(JsBinOp::Ge)),
            _ => Err(decline(
                OpClass::Rvalue,
                format!("`{op:?}` on a pointer operand"),
            )),
        }
    }

    /// Resolves an exact unsigned `<= 32`-bit constant from an already-lowered RHS expression,
    /// checking both inline numeric literals and materialized single-constant JIR `OpKind::Const`
    /// locals in `self.plan.names`.
    fn const_u32_expr(&self, expr: &Expr, bits: u32) -> Option<u32> {
        let unwrapped = match expr {
            Expr::Binary(JsBinOp::UShr | JsBinOp::BitOr, l, r)
                if matches!(r.as_ref(), Expr::Num(n) if *n == 0.0)
                    || matches!(r.as_ref(), Expr::RawNum(s) if s == "0") =>
            {
                l.as_ref()
            }
            other => other,
        };
        let mask_bits = |v: u128| -> u32 {
            if bits < 32 {
                (v as u32) & ((1u32 << bits) - 1)
            } else {
                v as u32
            }
        };
        match unwrapped {
            Expr::Num(n)
                if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= f64::from(u32::MAX) =>
            {
                Some(mask_bits(*n as u128))
            }
            Expr::RawNum(s) => s.parse::<u32>().ok().map(|v| mask_bits(u128::from(v))),
            Expr::Ident(name) => {
                if self.is_formal_param_name(name) {
                    return None;
                }
                let mut found: Option<u32> = None;
                for (&vid, mapped) in &self.plan.names {
                    if mapped != name {
                        continue;
                    }
                    let mut cur = vid;
                    let mut val = None;
                    for _ in 0..4 {
                        let def = self.def_of(cur)?;
                        match &def.kind {
                            OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Scalar {
                                bits: raw,
                                ..
                            }) => {
                                val = Some(mask_bits(*raw));
                                break;
                            }
                            OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
                            _ => return None,
                        }
                    }
                    let c = val?;
                    if let Some(prev) = found {
                        if prev != c {
                            return None;
                        }
                    } else {
                        found = Some(c);
                    }
                }
                found
            }
            _ => None,
        }
    }

    /// `op v` (`rvalue.rs::codegen_unop`).
    pub fn unary(&self, op: UnaryOp, ty: TypeId, value: Expr, int32_only: bool) -> Res<Expr> {
        let table = self.table;
        let apply_mask = |expr: Expr| {
            if int32_only
                && table.int_repr(ty) == IntRepr::Number
                && table.int_info(ty) == Some((false, 32))
            {
                value::simplify_i32_wrap(expr)
            } else {
                mask_ty(table, ty, expr)
            }
        };
        Ok(match op {
            UnaryOp::Not => {
                if value::is_bool(table, ty) {
                    jsast::not(value)
                } else {
                    let inner = if table.int_repr(ty) == IntRepr::Number {
                        value::strip_32bit_wrap(value)
                    } else {
                        value
                    };
                    apply_mask(jsast::bit_not(inner))
                }
            }
            UnaryOp::Neg => {
                if value::float_bits(table, ty).is_some() {
                    jsast::neg(value)
                } else {
                    apply_mask(jsast::neg(value))
                }
            }
            UnaryOp::PtrMetadata => self.ptr_metadata(ty, value)?,
        })
    }

    /// `v as to` (`rvalue.rs::codegen_cast`).
    pub fn cast(
        &mut self,
        kind: CastKind,
        from_ty: TypeId,
        to_ty: TypeId,
        value: Expr,
    ) -> Res<Expr> {
        self.cast_with_flags(kind, from_ty, to_ty, value, false, false)
    }

    pub fn cast_with_flags(
        &mut self,
        kind: CastKind,
        from_ty: TypeId,
        to_ty: TypeId,
        value: Expr,
        int32_only: bool,
        smi_i31: bool,
    ) -> Res<Expr> {
        let table = self.table;
        match kind {
            CastKind::IntToInt => self.int_to_int(from_ty, to_ty, value, int32_only, smi_i31),
            CastKind::FloatToInt => self.float_to_int(to_ty, value),
            CastKind::IntToFloat => {
                if table.int_repr(from_ty) == IntRepr::BigInt
                    && value::float_bits(table, to_ty) == Some(32)
                {
                    return Ok(shim_call(ShimHelper::I2f32Big, vec![value]));
                }
                let value = match table.int_repr(from_ty) {
                    IntRepr::BigInt => jsast::to_number(value),
                    IntRepr::Number => value,
                };
                Ok(float_round(table, to_ty, value))
            }
            CastKind::FloatToFloat => Ok(float_round(table, to_ty, value)),
            CastKind::PtrToPtr | CastKind::FnPtrToPtr => {
                let (Some(from_pointee), Some(to_pointee)) = (
                    value::pointee_of(table, from_ty),
                    value::pointee_of(table, to_ty),
                ) else {
                    return Ok(value);
                };
                let value = if !value::is_raw(table, from_ty) && value::is_raw(table, to_ty) {
                    self.ref_to_raw(from_pointee, value)
                } else {
                    value
                };
                // A `str` arm asks whether the target is mutable (`as_bytes_mut`), which only the
                // pointer types say.
                if let Some(converted) = self.cast_str_ptr(from_ty, to_ty, value.clone()) {
                    return converted;
                }
                // Two trait-object pointers with the same principal trait (differing only in
                // auto traits or lifetimes) share the exact `{ ptr, meta }` representation.
                if let (
                    Some(TypeKind::Dynamic { principal: a, .. }),
                    Some(TypeKind::Dynamic { principal: b, .. }),
                ) = (
                    value::kind(table, table.peeled(from_pointee)),
                    value::kind(table, table.peeled(to_pointee)),
                ) {
                    if a == b || b.is_none() {
                        return Ok(value);
                    }
                }
                if let Some(converted) =
                    self.try_cast_byte_struct_pointees(from_pointee, to_pointee, &value)
                {
                    return Ok(converted);
                }
                match self.cast_scalar_reinterp_ptr(from_pointee, to_pointee, value) {
                    Ok(converted) => Ok(converted),
                    Err(value) => self.cast_pointer(from_pointee, to_pointee, value),
                }
            }
            CastKind::PointerExposeProvenance => {
                let address = match value::pointee_of(table, from_ty) {
                    Some(pointee) => self.ptr_addr(pointee, value),
                    None if matches!(value::kind(table, from_ty), Some(TypeKind::FnPtr { .. })) => {
                        shim_call(ShimHelper::Addr, vec![value, jsast::num(1.0)])
                    }
                    None => value,
                };
                let address = if table.int_repr(to_ty) == IntRepr::BigInt {
                    jsast::to_bigint(address)
                } else {
                    address
                };
                Ok(mask_ty(table, to_ty, address))
            }
            CastKind::PointerWithExposedProvenance | CastKind::Subtype => {
                match self.cast_str_ptr(from_ty, to_ty, value.clone()) {
                    Some(converted) => converted,
                    None => Ok(value),
                }
            }
            CastKind::PointerCoercion => self.pointer_coercion(from_ty, to_ty, value),
            CastKind::DynUpcast { slot } => self.dyn_upcast(from_ty, to_ty, value, slot),
            CastKind::Transmute => {
                if let Some(converted) = self.try_transmute_byte_struct_ptr(from_ty, to_ty, &value)
                {
                    return Ok(converted);
                }
                if let Some(splat) =
                    self.try_fold_byte_splat_expr(from_ty, to_ty, &value, int32_only)
                {
                    return Ok(splat);
                }
                self.transmute(from_ty, to_ty, value)
            }
        }
    }

    /// Intercepts thin pointer transmutes (`*mut ByteStruct <-> NonNull<u8>` / `*mut u8`) before
    /// `unsize.rs::try_transmute` delegates to `cast_pointer` (`reproject_to_field` / `pod_view`).
    pub(super) fn try_transmute_byte_struct_ptr(
        &self,
        from_ty: TypeId,
        to_ty: TypeId,
        value: &Expr,
    ) -> Option<Expr> {
        let table = self.table;
        let from_ptr = table.peeled(from_ty);
        let to_ptr = table.peeled(to_ty);
        if !value::is_raw(table, to_ptr) {
            return None;
        }
        let from_pointee = value::pointee_of(table, from_ptr)?;
        let to_pointee = value::pointee_of(table, to_ptr)?;
        if !table.get(from_pointee).is_some_and(|d| d.layout.is_sized())
            || !table.get(to_pointee).is_some_and(|d| d.layout.is_sized())
        {
            return None;
        }
        let raw_value = if !value::is_raw(table, from_ptr) {
            self.ref_to_raw(from_pointee, value.clone())
        } else {
            value.clone()
        };
        self.try_cast_byte_struct_pointees(from_pointee, to_pointee, &raw_value)
    }

    /// Casts raw pointers between byte integers (`u8`/`i8`) and 1-byte indirect structs (e.g.
    /// `Dummy { _data: u8 }`, `Foo(u8)`, `N(u8)`, `D(bool)`):
    ///
    /// - `*mut ByteStruct` / `*mut [ByteStruct]` -> `*mut u8`: emits `__rt.pod_view` instead of
    ///   `reproject_to_field`'s `{ $b: ptr.$b[ptr.$o], $o: field }`, keeping heap provenance intact
    ///   for `dealloc`, `realloc`, uninit buffers, and slice indexing past element 0.
    /// - `*mut u8` / `*mut [u8]` -> `*mut ByteStruct`: emits `__rt.unscale_1_ind` so fresh heap
    ///   allocations retain a live JS Array of `ByteStruct` objects (allowing in-place `&mut T`
    ///   mutations such as `Clone::clone_from` and `Drop::drop`), while existing byte buffers fall
    ///   back to `__rt.pod_view`.
    fn try_cast_byte_struct_pointees(
        &self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        value: &Expr,
    ) -> Option<Expr> {
        let table = self.table;
        let to = table.peeled(to_pointee);
        let from_peeled = table.peeled(from_pointee);
        let elem_from = match value::kind(table, from_peeled) {
            Some(TypeKind::Slice(element)) => table.peeled(*element),
            _ => from_peeled,
        };
        if elem_from == to {
            return None;
        }
        let is_byte_int = |ty: TypeId| {
            matches!(
                value::kind(table, ty),
                Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                })
            )
        };
        let is_one_byte_indirect = |ty: TypeId| {
            table.is_indirect(ty)
                && value::size_of(table, ty) == Some(1)
                && !matches!(value::kind(table, ty), Some(TypeKind::Array { .. }))
        };
        if is_byte_int(to) && is_one_byte_indirect(elem_from) {
            let read_arrow = super::pod_codec::pod_transmute_arrow(self, elem_from, to, true)?;
            let write_arrow = super::pod_codec::pod_transmute_arrow(self, to, elem_from, true)
                .unwrap_or_else(jsast::null);
            return Some(shim_call(
                ShimHelper::PodView,
                vec![value.clone(), read_arrow, write_arrow],
            ));
        }
        if is_byte_int(elem_from) && is_one_byte_indirect(to) {
            let read_arrow = super::pod_codec::pod_transmute_arrow(self, elem_from, to, true)?;
            let write_arrow = super::pod_codec::pod_transmute_arrow(self, to, elem_from, true)
                .unwrap_or_else(jsast::null);
            let zero_factory = self.zero_factory(to);
            return Some(shim_call(
                ShimHelper::Unscale1Ind,
                vec![value.clone(), zero_factory, read_arrow, write_arrow],
            ));
        }
        None
    }

    /// Reinterprets a raw pointer between two different-width multi-byte scalar or thin-pointer
    /// element types (for example `*const *const ()` / `*const [*const ()]` -> `*const u64` in
    /// `core::any::TypeId::hash`) by composing `__rt.scale_scalar` and `__rt.unscale_scalar`.
    ///
    /// Returns `Err(value)` unchanged when the cast is not a cross-width multi-byte scalar
    /// reinterpretation so the normal pointer cast matrix handles it.
    pub(super) fn cast_scalar_reinterp_ptr(
        &self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        value: Expr,
    ) -> Result<Expr, Expr> {
        let table = self.table;
        let to = table.peeled(to_pointee);
        if table.is_zst(to) || table.is_indirect(to) {
            return Err(value);
        }
        let Some(to_size) = value::size_of(table, to).filter(|&s| s > 1) else {
            return Err(value);
        };
        let Some(to_kind) = reinterp_scalar_kind(table, to) else {
            return Err(value);
        };
        let mut from = table.peeled(from_pointee);
        let mut unwrap_arrays = 0u32;
        for _ in 0..16 {
            match value::kind(table, from) {
                Some(TypeKind::Slice(element)) => {
                    from = table.peeled(*element);
                }
                Some(TypeKind::Array { element, .. }) => {
                    from = table.peeled(*element);
                    unwrap_arrays += 1;
                }
                _ => break,
            }
        }
        if from == to || table.is_zst(from) || table.is_indirect(from) {
            return Err(value);
        }
        let Some(from_size) = value::size_of(table, from).filter(|&s| s > 1) else {
            return Err(value);
        };
        let Some(from_kind) = reinterp_scalar_kind(table, from) else {
            return Err(value);
        };
        // Same-width reinterpretation only needs byte-view conversion when the JS value
        // representations diverge (float <-> integer bits, e.g. `&[f32]` <-> `&[u32]`).
        if from_size == to_size && from_kind.starts_with('f') == to_kind.starts_with('f') {
            return Err(value);
        }
        let mut ptr_expr = value;
        for _ in 0..unwrap_arrays {
            ptr_expr = shim_call(ShimHelper::Unwindow, vec![ptr_expr]);
        }
        let scaled = shim_call(
            ShimHelper::ScaleScalar,
            vec![
                ptr_expr,
                jsast::num(from_size as f64),
                jsast::string(from_kind),
            ],
        );
        Ok(shim_call(
            ShimHelper::UnscaleScalar,
            vec![
                scaled,
                jsast::num(to_size as f64),
                self.zero_factory(to),
                jsast::string(to_kind),
            ],
        ))
    }

    /// The pointer coercions, told apart by their two types (`rvalue.rs:601-668`).
    fn pointer_coercion(&mut self, from_ty: TypeId, to_ty: TypeId, value: Expr) -> Res<Expr> {
        let table = self.table;
        let from_kind = value::kind(table, from_ty);
        let to_kind = value::kind(table, to_ty);
        match (from_kind, to_kind) {
            // `ReifyFnPointer`: the function item itself, by name. The *operand* cannot say which
            // one — a `FnDef` is zero-sized, so its value is `undefined` — and neither can `def`,
            // which may be a trait method the impl resolves. The type table carries the resolved
            // instance for this cast.
            (
                Some(TypeKind::FnDef {
                    instance: Some(instance),
                    ..
                }),
                Some(TypeKind::FnPtr { .. }),
            ) => Ok(jsast::id(
                self.interns
                    .str(instance.link_name)
                    .unwrap_or("")
                    .to_owned(),
            )),
            (Some(TypeKind::FnDef { .. }), Some(TypeKind::FnPtr { .. })) => Err(decline(
                OpClass::Cast,
                "a `fn` pointer to a function item that does not resolve to one instance",
            )),
            // `ClosureFnPointer`: the `FnOnce::call_once` shim of the closure, which takes the
            // environment as its first parameter. Only a non-capturing closure coerces, so that
            // environment is zero-sized and `undefined` is the whole of it — but it still occupies
            // a parameter slot, so the coercion wraps the shim to pass that `undefined` back in.
            (
                Some(TypeKind::Closure {
                    fn_pointer_shim: Some(shim),
                    ..
                }),
                Some(TypeKind::FnPtr { sig }),
            ) => {
                let target = jsast::id(self.interns.str(shim.link_name).unwrap_or("").to_owned());
                let arity = self
                    .interns
                    .sig(*sig)
                    .map(|descriptor| descriptor.inputs.len())
                    .unwrap_or_default();
                let params: Vec<String> = (0..arity).map(|index| format!("$a{index}")).collect();
                let mut arguments = vec![jsast::undefined()];
                arguments.extend(params.iter().cloned().map(jsast::id));
                Ok(jsast::arrow(params, jsast::call(target, arguments)))
            }
            (Some(TypeKind::Closure { .. }), Some(TypeKind::FnPtr { .. })) => Err(decline(
                OpClass::Cast,
                "a closure coerced to a `fn` pointer whose `call_once` shim the type table does \
                 not record",
            )),
            (
                Some(TypeKind::RawPointer {
                    pointee: from_pointee,
                    ..
                }),
                Some(TypeKind::RawPointer {
                    pointee: to_pointee,
                    ..
                }),
            ) if from_pointee == to_pointee => {
                if let Some(converted) = self.cast_str_ptr(from_ty, to_ty, value.clone()) {
                    return converted;
                }
                Ok(value)
            }
            (
                Some(TypeKind::RawPointer {
                    pointee: from_pointee,
                    ..
                }),
                Some(TypeKind::RawPointer {
                    pointee: to_pointee,
                    ..
                }),
            ) if matches!(
                (value::kind(table, *from_pointee), value::kind(table, *to_pointee)),
                (Some(TypeKind::Array { element, .. }), Some(_)) if table.peeled(*element) == table.peeled(*to_pointee)
            ) =>
            {
                // `ArrayToPointer`.
                Ok(ptr::slot(ptr::slot_element(value), jsast::num(0)))
            }
            _ => self.coerce_unsized(value, from_ty, to_ty),
        }
    }

    /// `Unsize` (`unsize.rs::coerce_unsized`), without the rows that need a vtable name.
    fn coerce_unsized(&mut self, value: Expr, from_ty: TypeId, to_ty: TypeId) -> Res<Expr> {
        let table = self.table;
        let from_kind = value::kind(table, from_ty);
        let to_kind = value::kind(table, to_ty);
        match (from_kind, to_kind) {
            (
                Some(
                    TypeKind::Reference {
                        pointee: source, ..
                    }
                    | TypeKind::RawPointer {
                        pointee: source, ..
                    },
                ),
                Some(
                    TypeKind::Reference {
                        pointee: target, ..
                    }
                    | TypeKind::RawPointer {
                        pointee: target, ..
                    },
                ),
            ) => {
                let raw = value::is_raw(table, from_ty);
                let (source, target) = (*source, *target);
                if table.unsized_tail(target).is_some() {
                    return self.fatten_tail(value, source, target);
                }
                let (source_tail, target_tail) = self.lockstep_tails(source, target)?;
                self.fatten(value, source_tail, target_tail, raw)
            }
            (Some(TypeKind::Adt { .. }), Some(TypeKind::Adt { .. })) => {
                let (Some(from_field), Some(to_field)) = (
                    table.transparent_field(from_ty),
                    table.transparent_field(to_ty),
                ) else {
                    return self.coerce_unsized_struct(value, from_ty, to_ty);
                };
                self.coerce_unsized(value, from_field.ty, to_field.ty)
            }
            _ => Err(decline(
                OpClass::Unsize,
                "an unsizing coercion between types that are neither pointers nor structs",
            )),
        }
    }

    /// The struct row of `coerce_unsized`: `Adt<..>` to the same `Adt<..>` with one field
    /// coerced.
    fn coerce_unsized_struct(&mut self, value: Expr, from_ty: TypeId, to_ty: TypeId) -> Res<Expr> {
        let table = self.table;
        let (Some(from), Some(to)) = (
            table.get(table.peeled(from_ty)),
            table.get(table.peeled(to_ty)),
        ) else {
            return Err(decline(OpClass::Unsize, "unsize of unknown types"));
        };
        let (
            TypeKind::Adt {
                def: def_a,
                kind: AdtKind::Struct {
                    fields: fields_a, ..
                },
                ..
            },
            TypeKind::Adt {
                def: def_b,
                kind: AdtKind::Struct {
                    fields: fields_b, ..
                },
                ..
            },
        ) = (&from.kind, &to.kind)
        else {
            return Err(decline(OpClass::Unsize, "unsize between non-structs"));
        };
        if def_a != def_b {
            return Err(decline(
                OpClass::Unsize,
                "unsize between two different structs",
            ));
        }
        let (setup, mut operands) =
            OperandEvaluation::Materialize.capture(vec![value], |value| self.temp(value));
        let value = operands.pop().expect("one unsizing operand");
        let mut entries = Vec::with_capacity(fields_a.len());
        let mut coerced = false;
        for (field_a, field_b) in fields_a.iter().zip(fields_b) {
            let key = value::key_name(self.interns, field_a.key).unwrap_or_default();
            let read = jsast::member(value.clone(), key.clone());
            if field_a.ty == field_b.ty || table.is_zst(field_a.ty) {
                entries.push((key, read));
                continue;
            }
            if coerced {
                return Err(decline(
                    OpClass::Unsize,
                    "a struct with more than one field to unsize",
                ));
            }
            coerced = true;
            entries.push((key, self.coerce_unsized(read, field_a.ty, field_b.ty)?));
        }
        if coerced {
            Ok(Lowered::Value(setup, jsast::object(entries))
                .into_expr()
                .expect("operand captures are assignments"))
        } else {
            Err(decline(
                OpClass::Unsize,
                "cannot unsize a struct: no field of it changes type",
            ))
        }
    }

    /// `struct_lockstep_tails_for_codegen` over the table: walk both types down their last
    /// field until they differ.
    fn lockstep_tails(&self, source: TypeId, target: TypeId) -> Res<(TypeId, TypeId)> {
        let table = self.table;
        let (mut source, mut target) = (source, target);
        for _ in 0..16 {
            let step_pair = |a_id: TypeId, b_id: TypeId| -> Option<(TypeId, TypeId)> {
                let (a, b) = (table.get(a_id)?, table.get(b_id)?);
                match (&a.kind, &b.kind) {
                    (
                        TypeKind::Adt {
                            def: def_a,
                            kind: AdtKind::Struct { fields: fa, .. },
                            ..
                        },
                        TypeKind::Adt {
                            def: def_b,
                            kind: AdtKind::Struct { fields: fb, .. },
                            ..
                        },
                    ) if def_a == def_b => {
                        let fa = fa.last()?;
                        let fb = fb.last()?;
                        Some((fa.ty, fb.ty))
                    }
                    (TypeKind::Tuple(ta), TypeKind::Tuple(tb)) if ta.len() == tb.len() => {
                        Some((*ta.last()?, *tb.last()?))
                    }
                    _ => None,
                }
            };
            // Step unpeeled first so `repr(transparent)` wrappers over ZST sized tails (e.g.
            // `ManuallyDrop<[Zst; 2]> -> ManuallyDrop<[Zst]>`, where the sized side has no
            // non-ZST field and therefore `js.transparent == None`) descend in lockstep.
            if let Some((next_source, next_target)) = step_pair(source, target) {
                source = next_source;
                target = next_target;
                continue;
            }
            let (peeled_source, peeled_target) = (table.peeled(source), table.peeled(target));
            if let Some((next_source, next_target)) = step_pair(peeled_source, peeled_target) {
                source = next_source;
                target = next_target;
                continue;
            }
            break;
        }
        Ok((source, target))
    }

    /// `unsize.rs::fatten_tail`.
    fn fatten_tail(&mut self, value: Expr, source: TypeId, target: TypeId) -> Res<Expr> {
        let table = self.table;
        let (source_tail, target_tail) = self.lockstep_tails(source, target)?;
        let meta = match (
            value::kind(table, source_tail),
            value::kind(table, target_tail),
        ) {
            (Some(TypeKind::Array { length, .. }), Some(TypeKind::Slice(_))) => {
                jsast::num(*length as f64)
            }
            (_, Some(TypeKind::Dynamic { principal, .. })) => {
                jsast::id(self.vtable_name(source_tail, *principal)?)
            }
            _ => {
                return Err(decline(
                    OpClass::Unsize,
                    "a struct tail unsizing that is not array to slice",
                ))
            }
        };

        Ok(ptr::fat_dyn(value, meta))
    }

    /// `unsize.rs::fatten`, without the `dyn` rows that need a vtable name.
    fn fatten(&mut self, value: Expr, source: TypeId, target: TypeId, raw: bool) -> Res<Expr> {
        let table = self.table;
        match (value::kind(table, source), value::kind(table, target)) {
            (Some(TypeKind::Array { element, length }), Some(TypeKind::Slice(_))) => {
                let len = *length;
                if len == 0 && !raw {
                    if let Some(layout) = self.soa_layout(*element) {
                        let pre = (!jsast::is_droppable(&value)).then_some(value);
                        return Ok(super::ptr::sequenced(
                            pre,
                            super::soa::empty_slice_expr(layout),
                        ));
                    }
                    if !table.is_zst(*element) {
                        if matches!(&value, Expr::Array(items) if items.is_empty())
                            || matches!(value, Expr::Undefined)
                        {
                            return Ok(self.empty_slice_expr(value, *element));
                        }
                        if let Expr::Num(n) = value {
                            if n > 0.0 && n < 4096.0 {
                                return Ok(shim_call(
                                    ShimHelper::SliceFromParts,
                                    vec![value, jsast::num(0)],
                                ));
                            }
                        }
                        return Ok(shim_call(
                            ShimHelper::UnwindowSlice,
                            vec![value, jsast::num(0)],
                        ));
                    }
                    return Ok(self.empty_slice_expr(value, *element));
                }
                if !raw || table.is_zst(*element) {
                    return Ok(ptr::fat_slice(value, jsast::num(0), jsast::num(len as f64)));
                }
                Ok(shim_call(
                    ShimHelper::UnwindowSlice,
                    vec![value, jsast::num(len as f64)],
                ))
            }
            (
                Some(TypeKind::Dynamic { principal: a, .. }),
                Some(TypeKind::Dynamic { principal: b, .. }),
            ) => {
                if a == b || b.is_none() {
                    return Ok(value);
                }
                // Which supertrait slot to read is `tcx.supertrait_vtable_slot`'s answer, and no
                // part of JIR-S records it.
                Err(decline(
                    OpClass::Unsize,
                    "a `dyn` upcast, which needs the supertrait vtable slot",
                ))
            }
            // `&T -> &dyn Trait`: the concrete value is the pointer, the vtable is the metadata.
            // The data half is the *reference*, even when the pointer being coerced is a raw one:
            // a vtable's entries take their receiver the way every other function does.
            (_, Some(TypeKind::Dynamic { principal, .. })) => {
                let meta = jsast::id(self.vtable_name(source, *principal)?);
                let value = if raw {
                    self.raw_to_ref(source, value)
                } else {
                    value
                };
                Ok(ptr::fat_dyn(value, meta))
            }
            _ => Err(decline(
                OpClass::Unsize,
                "an unsizing coercion with no known row",
            )),
        }
    }

    /// Lowers a non-raw zero-length array-to-slice unsizing (`&[T; 0] -> &[T]` /
    /// `&mut [T; 0] -> &mut [T]`) without redundant `[] || []` expressions or per-call empty
    /// buffer allocations.
    fn empty_slice_expr(&mut self, value: Expr, element: TypeId) -> Expr {
        let can_hoist = self.opts.is_optimized()
            && !self.items.is_empty()
            && self
                .table
                .get(self.table.peeled(element))
                .and_then(|d| d.layout.align())
                .unwrap_or(1)
                <= 16;
        match value {
            Expr::Array(ref items) if items.is_empty() => {
                if can_hoist {
                    self.hoisted_empty_slice()
                } else {
                    ptr::fat_slice(value, jsast::num(0), jsast::num(0))
                }
            }
            Expr::Undefined => {
                if can_hoist {
                    self.hoisted_empty_slice()
                } else {
                    ptr::fat_slice(jsast::array(Vec::new()), jsast::num(0), jsast::num(0))
                }
            }
            Expr::Array(_) | Expr::Object(_) => ptr::fat_slice(value, jsast::num(0), jsast::num(0)),
            other => {
                let fallback = if can_hoist {
                    self.hoisted_empty_buf()
                } else {
                    jsast::array(Vec::new())
                };
                ptr::fat_slice(
                    jsast::binary(JsBinOp::Or, other, fallback),
                    jsast::num(0),
                    jsast::num(0),
                )
            }
        }
    }

    fn hoisted_empty_buf(&mut self) -> Expr {
        const NAME: &str = "$es_ebuf";
        self.state
            .hoisted_consts
            .entry(rcgjs_object::item::JsName::new(NAME.to_owned()))
            .or_insert_with(|| jsast::array(Vec::new()));
        jsast::id(NAME)
    }

    fn hoisted_empty_slice(&mut self) -> Expr {
        const NAME: &str = "$es_esl";
        self.state
            .hoisted_consts
            .entry(rcgjs_object::item::JsName::new(NAME.to_owned()))
            .or_insert_with(|| {
                ptr::fat_slice(jsast::array(Vec::new()), jsast::num(0), jsast::num(0))
            });
        jsast::id(NAME)
    }

    /// `as` between two integer types (`rvalue.rs::codegen_int_to_int`).
    fn int_to_int(
        &self,
        from_ty: TypeId,
        to_ty: TypeId,
        value: Expr,
        int32_only: bool,
        smi_i31: bool,
    ) -> Res<Expr> {
        let table = self.table;
        if value::is_char(table, to_ty) {
            return Ok(value);
        }
        let Some((signed, bits)) = table.int_info(to_ty) else {
            return Err(decline(OpClass::Cast, "IntToInt into a non-integer"));
        };
        let to_repr = table.int_repr(to_ty);
        if value::is_bool(table, from_ty) {
            return Ok(match to_repr {
                IntRepr::BigInt => jsast::cond(value, jsast::bigint(1), jsast::bigint(0)),
                IntRepr::Number => jsast::cond(value, jsast::num(1), jsast::num(0)),
            });
        }
        Ok(match (table.int_repr(from_ty), to_repr) {
            (IntRepr::Number, IntRepr::Number) => {
                if let Some((from_signed, from_bits)) = table.int_info(from_ty) {
                    // Narrower unsigned types (`u8`, `u16`) and all signed `<= 32`-bit types are
                    // already V8 Smi / Int32 values, so lossless casts need no mask. Keep `>>> 0`
                    // on non-`int32_only` 32-bit unsigned-to-unsigned casts (`u32 as usize`) so
                    // V8 TurboFan narrows `Double`-represented `u32` object fields (e.g. fields
                    // storing `u32::MAX`) back to `Word32` before array indexing; `simplify_u32_wrap`
                    // still drops it when the operand already produces a `Uint32`.
                    let lossless = (!from_signed
                        && !signed
                        && (from_bits < bits || (from_bits == 32 && int32_only)))
                        || (from_signed && signed && from_bits <= bits)
                        || (!from_signed && signed && from_bits < bits)
                        || (int32_only && from_signed && !signed && from_bits == 32 && bits == 32);
                    if lossless {
                        return Ok(value);
                    }
                }
                if (int32_only || smi_i31) && !signed && bits == 32 {
                    value::simplify_i32_wrap(value)
                } else {
                    mask_ty(table, to_ty, value)
                }
            }
            (IntRepr::Number, IntRepr::BigInt) => {
                jsast::bigint_mask(signed, bits, jsast::to_bigint(value))
            }
            (IntRepr::BigInt, IntRepr::BigInt) => jsast::bigint_mask(signed, bits, value),
            (IntRepr::BigInt, IntRepr::Number) => {
                jsast::to_number(jsast::bigint_mask(signed, bits, value))
            }
        })
    }

    /// A float to integer cast (`rvalue.rs::codegen_float_to_int`).
    fn float_to_int(&mut self, to_ty: TypeId, value: Expr) -> Res<Expr> {
        let Some((signed, bits)) = self.table.int_info(to_ty) else {
            return Err(decline(OpClass::Cast, "FloatToInt into a non-integer"));
        };
        Ok(match self.table.int_repr(to_ty) {
            IntRepr::BigInt => shim_call(
                ShimHelper::F2iBig,
                vec![value, jsast::num(bits), jsast::boolean(signed)],
            ),
            IntRepr::Number => {
                let (min, max) = if signed {
                    (
                        -(2f64.powi(bits as i32 - 1)),
                        2f64.powi(bits as i32 - 1) - 1.0,
                    )
                } else {
                    (0.0, 2f64.powi(bits as i32) - 1.0)
                };
                if self.opts.is_optimized() {
                    let (setup, x) =
                        if matches!(value, Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_)) {
                            (Vec::new(), value)
                        } else {
                            let (bind, tmp) = self.temp(value);
                            (vec![bind], tmp)
                        };
                    let inline = if signed {
                        jsast::cond(
                            jsast::binary(JsBinOp::Le, x.clone(), jsast::num(min)),
                            jsast::num(min),
                            jsast::cond(
                                jsast::binary(JsBinOp::Ge, x.clone(), jsast::num(max)),
                                jsast::num(max),
                                jsast::i32_wrap(x),
                            ),
                        )
                    } else {
                        let trunc = if bits == 32 {
                            jsast::u32_wrap(x.clone())
                        } else {
                            jsast::i32_wrap(x.clone())
                        };
                        jsast::cond(
                            jsast::binary(JsBinOp::Ge, x.clone(), jsast::num(max)),
                            jsast::num(max),
                            jsast::cond(
                                jsast::binary(JsBinOp::Gt, x, jsast::num(0.0)),
                                trunc,
                                jsast::num(0.0),
                            ),
                        )
                    };
                    Lowered::Value(setup, inline)
                        .into_expr()
                        .expect("operand captures are assignments")
                } else {
                    shim_call(
                        ShimHelper::F2i,
                        vec![value, jsast::num(min), jsast::num(max)],
                    )
                }
            }
        })
    }

    /// Lowers a `Cast` whose destination is a 64-bit integer `(lo, hi)` pair.
    pub(super) fn i64_cast_pair_stmts(
        &mut self,
        stmts: &mut Vec<Stmt>,
        kind: CastKind,
        from_ty: TypeId,
        to_ty: TypeId,
        operand: ValueId,
    ) -> Res<(Expr, Expr)> {
        let table = self.table;
        let to_signed = super::i64_pair::i64_signedness(table, to_ty).unwrap_or(false);
        match kind {
            CastKind::IntToInt => {
                if self.is_i64_ty(from_ty) {
                    return self.pair_of(operand);
                }
                let src = self.expr_of(operand)?;
                let is_bool = value::is_bool(table, from_ty);
                let (from_signed, from_bits) = table.int_info(from_ty).unwrap_or((false, 32));
                Ok(super::i64_pair::cast_to_i64_pair(
                    self,
                    stmts,
                    from_signed,
                    from_bits,
                    is_bool,
                    from_bits == 128,
                    src,
                ))
            }
            CastKind::FloatToInt => {
                let src = self.expr_of(operand)?;
                Ok(super::i64_pair::float_to_i64_pair(
                    self, stmts, to_signed, src,
                ))
            }
            CastKind::Transmute => {
                if let Some(pair) =
                    self.try_fold_byte_splat_to_i64_pair(stmts, from_ty, to_ty, operand)?
                {
                    return Ok(pair);
                }
                self.transmute_to_i64_pair(stmts, from_ty, to_ty, operand)
            }
            CastKind::PointerExposeProvenance => {
                let operand_expr = self.expr_of(operand)?;
                let expr = self.cast(kind, from_ty, to_ty, operand_expr)?;
                let expr = super::i64_pair::materialize(self, stmts, expr);
                Ok(super::i64_pair::unpack_bigint_exprs(expr))
            }
            CastKind::Subtype => self.pair_of(operand),
            _ => Err(decline(
                OpClass::Cast,
                format!("unsupported cast `{kind:?}` into `i64`/`u64`"),
            )),
        }
    }

    /// Lowers a `Cast` whose source is a 64-bit integer `(lo, hi)` pair and whose destination is
    /// NOT a 64-bit integer.
    pub(super) fn i64_cast_expr_stmts(
        &mut self,
        stmts: &mut Vec<Stmt>,
        kind: CastKind,
        from_ty: TypeId,
        to_ty: TypeId,
        operand: ValueId,
    ) -> Res<Expr> {
        let table = self.table;
        let from_signed = super::i64_pair::i64_signedness(table, from_ty).unwrap_or(false);
        match kind {
            CastKind::IntToInt => {
                let (lo, hi) = self.pair_of(operand)?;
                if value::is_char(table, to_ty) {
                    return Ok(lo);
                }
                let Some((signed, bits)) = table.int_info(to_ty) else {
                    return Err(decline(OpClass::Cast, "IntToInt into a non-integer"));
                };
                if table.int_repr(to_ty) == IntRepr::Number {
                    Ok(mask(IntRepr::Number, signed, bits, lo))
                } else {
                    Ok(jsast::bigint_mask(
                        signed,
                        bits,
                        super::i64_pair::pack_bigint(from_signed, lo, hi),
                    ))
                }
            }
            CastKind::IntToFloat => {
                let (lo, hi) = self.pair_of(operand)?;
                let float_bits = value::float_bits(table, to_ty).unwrap_or(64);
                Ok(super::i64_pair::i64_pair_to_float(
                    from_signed,
                    float_bits,
                    (lo, hi),
                ))
            }
            CastKind::Transmute => self.transmute_from_i64_pair(stmts, from_ty, to_ty, operand),
            CastKind::PointerWithExposedProvenance | CastKind::Subtype => {
                let operand_expr = self.expr_of(operand)?;
                self.cast(kind, from_ty, to_ty, operand_expr)
            }
            _ => Err(decline(
                OpClass::Cast,
                format!("unsupported cast `{kind:?}` from `i64`/`u64`"),
            )),
        }
    }

    /// A fresh aggregate (`rvalue.rs::codegen_aggregate`), given the already lowered fields.
    pub fn aggregate(
        &mut self,
        ty: TypeId,
        variant: u32,
        active_field: Option<u32>,
        values: Vec<Expr>,
        data_ty: Option<TypeId>,
    ) -> Res<Expr> {
        let table = self.table;
        let interns = self.interns;
        if table.is_zst(ty) {
            return Ok(jsast::undefined());
        }
        let Some(descriptor) = table.get(ty) else {
            return Err(decline(OpClass::Rvalue, "aggregate of an unknown type"));
        };
        // A transparent wrapper *is* its one non-1-ZST field.
        if let Some(inner) = descriptor.js.transparent {
            let is_union = matches!(
                descriptor.kind,
                TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                }
            );
            if is_union {
                if active_field.is_some_and(|active| active != inner.field) {
                    return Ok(value::uninit(table, inner.ty));
                }
                return Ok(values.into_iter().next().unwrap_or_else(jsast::undefined));
            }
            return Ok(values
                .into_iter()
                .nth(inner.field as usize)
                .unwrap_or_else(jsast::undefined));
        }
        match &descriptor.kind {
            TypeKind::Array { element, length } => {
                if self.opts.is_optimized()
                    && !table.needs_clone(*element)
                    && (8..=0x7fff_ffff).contains(length)
                    && values.len() == *length as usize
                {
                    if let Some((ctor, is_float)) = typed_array_ctor(table, *element) {
                        let crosses_union = table.crosses_transparent_union(*element);
                        if values
                            .iter()
                            .all(|v| is_typed_array_zero_elem(v, is_float, crosses_union))
                        {
                            return Ok(jsast::new(
                                jsast::id(ctor),
                                vec![jsast::num(*length as f64)],
                            ));
                        }
                        if let Some(first) = values.first() {
                            if super::ast_util::is_pure_atom(first)
                                && values.iter().skip(1).all(|v| v == first)
                            {
                                let alloc =
                                    jsast::new(jsast::id(ctor), vec![jsast::num(*length as f64)]);
                                return Ok(jsast::method_call(alloc, "fill", vec![first.clone()]));
                            }
                        }
                    }
                }
                Ok(jsast::array(values))
            }
            TypeKind::Closure { .. } | TypeKind::CoroutineClosure { .. } => {
                Ok(jsast::array(values))
            }
            TypeKind::Coroutine(..) => {
                let upvars = values
                    .into_iter()
                    .enumerate()
                    .map(|(index, value)| (index.to_string(), value))
                    .collect();
                value::enum_value(table, interns, ty, 0, upvars)
                    .ok_or_else(|| decline(OpClass::Rvalue, "coroutine aggregate"))
            }
            TypeKind::Tuple(_) => Ok(if values.is_empty() {
                jsast::undefined()
            } else {
                jsast::array(values)
            }),
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Enum { variants, .. } => {
                    let Some(descriptor) = variants.get(variant as usize) else {
                        return Err(decline(OpClass::Rvalue, "aggregate of a missing variant"));
                    };
                    let mut entries = Vec::new();
                    match active_field {
                        Some(field) => {
                            if let (Some(value), Some(field)) = (
                                values.into_iter().next(),
                                descriptor.fields.get(field as usize),
                            ) {
                                entries.push((self.aggregate_key(field.key)?, value));
                            }
                        }
                        None => {
                            for (field, value) in descriptor.fields.iter().zip(values) {
                                if matches!(field.key, FieldKey::Transparent) {
                                    continue;
                                }
                                entries.push((self.aggregate_key(field.key)?, value));
                            }
                        }
                    }
                    value::enum_value(table, interns, ty, variant, entries)
                        .ok_or_else(|| decline(OpClass::Rvalue, "enum aggregate"))
                }
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    let mut entries = Vec::new();
                    match active_field {
                        Some(field) => {
                            if let (Some(value), Some(field)) =
                                (values.into_iter().next(), fields.get(field as usize))
                            {
                                entries.push((self.aggregate_key(field.key)?, value));
                            }
                        }
                        None => {
                            for (field, value) in fields.iter().zip(values) {
                                entries.push((self.aggregate_key(field.key)?, value));
                            }
                        }
                    }
                    Ok(jsast::object(entries))
                }
                AdtKind::Opaque => Err(decline(OpClass::Rvalue, "aggregate of an opaque type")),
            },
            TypeKind::RawPointer { pointee, .. } => {
                let mut values = values.into_iter();
                let (Some(data), Some(meta)) = (values.next(), values.next()) else {
                    return Err(decline(
                        OpClass::Rvalue,
                        "a raw pointer aggregate needs a data pointer and its metadata",
                    ));
                };
                if matches!(value::kind(table, *pointee), Some(TypeKind::Dynamic { .. })) {
                    Ok(shim_call(ShimHelper::DynFromRaw, vec![data, meta]))
                } else {
                    let data_val = match &data {
                        Expr::Ident(name) => self.unique_ssa_ident_value(name),
                        _ => None,
                    };
                    let meta_val = match &meta {
                        Expr::Ident(name) => self.unique_ssa_ident_value(name),
                        _ => None,
                    };
                    let result_val =
                        self.infer_raw_ptr_aggregate_result(ty, *pointee, data_val, meta_val);
                    self.build_fat_for_value(
                        result_val, data_val, *pointee, true, data_ty, data, meta,
                    )
                }
            }
            other => Err(decline(
                OpClass::Rvalue,
                format!("aggregate of a `{other:?}` type"),
            )),
        }
    }

    fn aggregate_key(&self, key: FieldKey) -> Res<String> {
        match key {
            FieldKey::Name(id) => Ok(self.interns.str(id).unwrap_or("").to_owned()),
            FieldKey::Index(index) => Ok(index.to_string()),
            FieldKey::Transparent => Err(decline(
                OpClass::Rvalue,
                "a struct field with no key (zero-sized aggregate reached the object row)",
            )),
        }
    }

    /// `[v; N]` (`rvalue.rs`, `Repeat` arm). `element` is the element expression read without a
    /// clone; `is_constant` says whether it builds a fresh value at every evaluation.
    pub fn repeat(
        &mut self,
        element_ty: TypeId,
        element: Expr,
        count: u64,
        is_constant: bool,
    ) -> Expr {
        if self.opts.is_optimized()
            && matches!(count, 2 | 4 | 8)
            && matches!(
                value::kind(self.table, self.table.peeled(element_ty)),
                Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                })
            )
            && jsast::is_droppable(&element)
            && self.all_byte_repeats_folded_by_transmute(element_ty, count)
        {
            return jsast::undefined();
        }
        if !self.table.needs_clone(element_ty) {
            if self.opts.is_optimized() {
                if (8..=0x7fff_ffff).contains(&count) {
                    if let Some((ctor, is_float)) = typed_array_ctor(self.table, element_ty) {
                        let alloc = jsast::new(jsast::id(ctor), vec![jsast::num(count as f64)]);
                        let crosses_union = self.table.crosses_transparent_union(element_ty);
                        return if is_typed_array_zero_elem(&element, is_float, crosses_union) {
                            alloc
                        } else {
                            jsast::method_call(alloc, "fill", vec![element])
                        };
                    }
                }
                if count == 0 {
                    return if jsast::is_droppable(&element) {
                        jsast::array(Vec::new())
                    } else {
                        jsast::seq(vec![element, jsast::array(Vec::new())])
                    };
                }
                if count == 1 {
                    return jsast::array(vec![element]);
                }
                if count <= 16 {
                    if is_cheap_repeat_atom(&element) {
                        return jsast::array(vec![element; count as usize]);
                    }
                    let (bind, tmp) = self.temp(element);
                    return Lowered::Value(vec![bind], jsast::array(vec![tmp; count as usize]))
                        .into_expr()
                        .expect("temp binding is an assignment");
                }
                if count <= 256 {
                    return shim_call(
                        ShimHelper::ArrRepeat,
                        vec![jsast::num(count as f64), element],
                    );
                }
            }
            return jsast::method_call(
                jsast::new(jsast::id("Array"), vec![jsast::num(count as f64)]),
                "fill",
                vec![element],
            );
        }
        let (setup, mut elements) = OperandEvaluation::repeat(true, is_constant)
            .capture(vec![element], |value| self.temp(value));
        let element = elements.pop().expect("one repeat operand");
        let repeated = if self.opts.is_optimized() {
            if count == 0 {
                jsast::array(Vec::new())
            } else {
                let cloned = if is_constant {
                    element
                } else {
                    value::clone_expr_with(
                        self.table,
                        self.interns,
                        element_ty,
                        element,
                        self.nested_clone,
                    )
                };
                if count <= 4 {
                    jsast::array(vec![cloned; count as usize])
                } else {
                    shim_call(
                        ShimHelper::ArrRepeatFn,
                        vec![jsast::num(count as f64), jsast::arrow(vec![], cloned)],
                    )
                }
            }
        } else {
            let cloned = if is_constant {
                element
            } else {
                value::clone_expr_with(
                    self.table,
                    self.interns,
                    element_ty,
                    element,
                    self.nested_clone,
                )
            };
            jsast::call(
                jsast::member(jsast::id("Array"), "from"),
                vec![
                    jsast::object_of(vec![("length", jsast::num(count as f64))]),
                    jsast::arrow(vec![], cloned),
                ],
            )
        };
        Lowered::Value(setup, repeated)
            .into_expr()
            .expect("operand captures are assignments")
    }

    /// Folds `[x; 8]` / `[x, x, ..., x]` -> `u64`/`i64` transmutes (e.g. `u64::from_ne_bytes([x; 8])`
    /// in `hashbrown`) into `Math.imul(x & 255, 0x01010101)` for both `(lo, hi)` `Int32` lanes
    /// (or exact `Int32` constants for constant bytes), eliminating `new Uint8Array(8).fill(x)`.
    pub(super) fn try_fold_byte_splat_to_i64_pair(
        &mut self,
        stmts: &mut Vec<Stmt>,
        from_ty: TypeId,
        to_ty: TypeId,
        operand: ValueId,
    ) -> Res<Option<(Expr, Expr)>> {
        if !self.is_i64_ty(to_ty) || !is_byte_array_of_len(self.table, from_ty, 8) {
            return Ok(None);
        }
        let Some(splat_src) = self.extract_byte_splat_source(operand, 8) else {
            return Ok(None);
        };
        match splat_src {
            ByteSplatSource::Const(byte) => {
                let lane = u32::from(byte).wrapping_mul(0x0101_0101) as i32;
                let lit = jsast::num(f64::from(lane));
                Ok(Some((lit.clone(), lit)))
            }
            ByteSplatSource::Value(v) => {
                let x = self.expr_of(v)?;
                let byte = jsast::binary(jsast::BinOp::BitAnd, x, jsast::num(255));
                let splat = jsast::call(
                    jsast::member(jsast::id("Math"), "imul"),
                    vec![byte, jsast::num(f64::from(0x0101_0101u32))],
                );
                let lane = super::i64_pair::materialize(self, stmts, splat);
                Ok(Some((lane.clone(), lane)))
            }
        }
    }

    /// Folds `[x; 2]` -> `u16`/`i16` and `[x; 4]` -> `u32`/`i32` transmutes from an SSA `ValueId`.
    pub(super) fn try_fold_byte_splat_to_int(
        &mut self,
        from_ty: TypeId,
        to_ty: TypeId,
        operand: ValueId,
        int32_only: bool,
    ) -> Res<Option<Expr>> {
        let Some((signed, bits)) = self.table.int_info(to_ty) else {
            return Ok(None);
        };
        if !matches!(bits, 16 | 32) {
            return Ok(None);
        }
        let width = u64::from(bits / 8);
        if !is_byte_array_of_len(self.table, from_ty, width) {
            return Ok(None);
        }
        let Some(splat_src) = self.extract_byte_splat_source(operand, width) else {
            return Ok(None);
        };
        let expr = match splat_src {
            ByteSplatSource::Const(byte) => {
                fold_const_byte_splat_int(byte, bits, signed, int32_only)
            }
            ByteSplatSource::Value(v) => {
                let x = self.expr_of(v)?;
                fold_dyn_byte_splat_int(x, bits, signed, int32_only)
            }
        };
        Ok(Some(expr))
    }

    /// Folds a syntactic byte-splat expression (`new Uint8Array(N).fill(x)`, `new Uint8Array(N)`,
    /// `new Array(N).fill(x)`, or `[x, x, ...]`) transmuted to `u16`/`i16`/`u32`/`i32`.
    fn try_fold_byte_splat_expr(
        &self,
        from_ty: TypeId,
        to_ty: TypeId,
        value: &Expr,
        int32_only: bool,
    ) -> Option<Expr> {
        let (signed, bits) = self.table.int_info(to_ty)?;
        if !matches!(bits, 16 | 32) {
            return None;
        }
        let width = u64::from(bits / 8);
        if !is_byte_array_of_len(self.table, from_ty, width) {
            return None;
        }
        if let Some(elem) = extract_syntactic_byte_splat(value, width) {
            if let Expr::Num(n) = elem {
                if n.is_finite() && n.fract() == 0.0 && (-128.0..=255.0).contains(&n) {
                    return Some(fold_const_byte_splat_int(
                        n as i64 as u8,
                        bits,
                        signed,
                        int32_only,
                    ));
                }
            }
            return Some(fold_dyn_byte_splat_int(elem, bits, signed, int32_only));
        }
        if let Expr::Ident(var_name) = value {
            let mut matching = self
                .plan
                .names
                .iter()
                .filter_map(|(&v, name)| (name == var_name).then_some(v));
            let val_id = matching.next()?;
            if matching.next().is_some() {
                return None;
            }
            match self.extract_byte_splat_source(val_id, width)? {
                ByteSplatSource::Const(byte) => {
                    return Some(fold_const_byte_splat_int(byte, bits, signed, int32_only));
                }
                ByteSplatSource::Value(v) if !self.is_inline(v) => {
                    let elem_name = self.plan.names.get(&v)?;
                    return Some(fold_dyn_byte_splat_int(
                        jsast::id(elem_name.clone()),
                        bits,
                        signed,
                        int32_only,
                    ));
                }
                ByteSplatSource::Value(_) => {}
            }
        }
        None
    }

    /// True iff `v` has a lowered JS name in `self.plan.names` that is not shared with any other
    /// `ValueId` (so no phi/coalesced write can overwrite that JS binding between definition and use).
    fn has_unique_plan_name(&self, v: ValueId) -> bool {
        let Some(name) = self.plan.names.get(&v) else {
            return false;
        };
        self.plan
            .names
            .iter()
            .filter(|(_, n)| *n == name)
            .take(2)
            .count()
            == 1
    }

    /// Proves that none of the byte-array values in `chain` (nor any transitive `Move` alias, which
    /// shares the same JS array object without cloning) is ever mutated, borrowed, passed to a call
    /// or terminator edge, or otherwise escaped in `self.func`.
    fn byte_splat_chain_is_unmutated(&self, chain: &[ValueId]) -> bool {
        let mut checked = std::collections::BTreeSet::new();
        let mut frontier: std::collections::BTreeSet<ValueId> = chain.iter().copied().collect();
        while !frontier.is_empty() {
            let batch = std::mem::take(&mut frontier);
            for &v in &batch {
                checked.insert(v);
            }
            for block in &self.func.blocks {
                let mut bad_term = false;
                block.term.for_each_use(|u| {
                    if batch.contains(&u) {
                        bad_term = true;
                    }
                });
                if bad_term {
                    return false;
                }
                for op in block.all_ops() {
                    let mut uses_batch = false;
                    op.kind.for_each_use(|u| {
                        if batch.contains(&u) {
                            uses_batch = true;
                        }
                    });
                    if !uses_batch {
                        continue;
                    }
                    match &op.kind {
                        // `Copy` of `[u8; N]` clones the array, so mutations to the copy cannot
                        // affect the source value. (If the copy is on `chain`, it is already in
                        // `checked`/`batch`.)
                        OpKind::Copy(_) => {}
                        // `Move` forwards the same JS array object without cloning, so any
                        // downstream mutation/escape through the moved result mutates the source.
                        OpKind::Move(_) => {
                            if let Some(res) = op.result {
                                if !checked.contains(&res) {
                                    frontier.insert(res);
                                }
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            to,
                            ..
                        } if self.table.int_info(*to).is_some() => {}
                        OpKind::Intrinsic { name, args, .. }
                            if matches!(
                                self.interns.str(*name),
                                Some("transmute" | "transmute_unchecked")
                            ) && args.len() == 1
                                && op.result.is_some_and(|r| {
                                    self.table.int_info(self.func.values[r].ty).is_some()
                                }) => {}
                        OpKind::Field { .. } => {}
                        OpKind::Drop {
                            glue: rcgjs_object::jir::semantic::DropGlue::None,
                            ..
                        } => {}
                        _ => return false,
                    }
                }
            }
        }
        true
    }

    /// Resolves `operand` through `Copy`/`Move` to a `Repeat { v, count: width }` or homogeneous
    /// `Aggregate` of `width` byte elements, provided the byte array is never mutated/aliased
    /// before the transmute and reading `v` at the transmute site cannot reorder side effects.
    fn extract_byte_splat_source(&self, operand: ValueId, width: u64) -> Option<ByteSplatSource> {
        let mut cur = operand;
        let mut seen = std::collections::BTreeSet::new();
        let mut chain = Vec::new();
        while seen.insert(cur) {
            chain.push(cur);
            let op = self.def_of(cur)?;
            match &op.kind {
                OpKind::Copy(v) | OpKind::Move(v) => cur = *v,
                OpKind::Repeat { v, count } if *count == width => {
                    if !self.byte_splat_chain_is_unmutated(&chain) {
                        return None;
                    }
                    if let Some(c) = self.resolve_const_byte(*v) {
                        return Some(ByteSplatSource::Const(c));
                    }
                    if self.is_inline(cur) || (!self.is_inline(*v) && self.has_unique_plan_name(*v))
                    {
                        return Some(ByteSplatSource::Value(*v));
                    }
                    return None;
                }
                OpKind::Aggregate { fields, .. } if fields.len() == width as usize => {
                    let first = *fields.first()?;
                    if !self.byte_splat_chain_is_unmutated(&chain) {
                        return None;
                    }
                    if let Some(c) = self.resolve_const_byte(first) {
                        if fields[1..]
                            .iter()
                            .all(|f| self.resolve_const_byte(*f) == Some(c))
                        {
                            return Some(ByteSplatSource::Const(c));
                        }
                    }
                    if fields[1..].iter().all(|f| *f == first)
                        && (self.is_inline(cur)
                            || (!self.is_inline(first) && self.has_unique_plan_name(first)))
                    {
                        return Some(ByteSplatSource::Value(first));
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    fn resolve_const_byte(&self, mut v: ValueId) -> Option<u8> {
        let mut seen = std::collections::BTreeSet::new();
        while seen.insert(v) {
            let op = self.def_of(v)?;
            match op.kind {
                OpKind::Copy(inner) | OpKind::Move(inner) => v = inner,
                OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Scalar { bits, .. }) => {
                    return Some(bits as u8);
                }
                _ => return None,
            }
        }
        None
    }

    /// True iff `self.func` contains at least one `OpKind::Repeat` of `[element_ty; count]` and
    /// EVERY such repeat in `self.func` is consumed solely by a byte-splat integer `Transmute`
    /// (so non-inlined repeat bindings can emit droppable `undefined` and be removed by AST DCE).
    fn all_byte_repeats_folded_by_transmute(&self, element_ty: TypeId, count: u64) -> bool {
        let table = self.table;
        let peeled_el = table.peeled(element_ty);
        let target_bits = (count * 8) as u32;
        let mut seeds = Vec::new();
        for block in &self.func.blocks {
            for op in block.all_ops() {
                if let OpKind::Repeat { v, count: c } = op.kind {
                    if let Some(res) = op.result {
                        if c == count && table.peeled(self.func.values[v].ty) == peeled_el {
                            let safe_elem = self.resolve_const_byte(v).is_some()
                                || self.is_inline(res)
                                || (!self.is_inline(v) && self.has_unique_plan_name(v));
                            if !safe_elem {
                                return false;
                            }
                            seeds.push(res);
                        }
                    }
                }
            }
        }
        if seeds.is_empty() {
            return false;
        }
        let mut uses: Vec<Vec<Option<&mires_jir_ssa::repr::Op>>> =
            (0..self.func.values.len()).map(|_| Vec::new()).collect();
        for block in &self.func.blocks {
            for op in block.all_ops() {
                op.kind.for_each_use(|u| {
                    uses[u.0 as usize].push(Some(op));
                });
            }
            block.term.for_each_use(|u| {
                uses[u.0 as usize].push(None);
            });
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut queue = seeds;
        while let Some(v) = queue.pop() {
            if !seen.insert(v) {
                continue;
            }
            for site in &uses[v.0 as usize] {
                let Some(op) = site else {
                    return false;
                };
                match &op.kind {
                    OpKind::Copy(_) | OpKind::Move(_) => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: cast_src,
                        to,
                        ..
                    } if matches!(table.int_info(*to), Some((_, b)) if b == target_bits)
                        && ((target_bits == 64 && self.is_i64_ty(*to))
                            || (target_bits != 64
                                && !self.is_inline(*cast_src)
                                && self.has_unique_plan_name(*cast_src))) => {}
                    OpKind::Intrinsic { name, .. }
                        if matches!(
                            self.interns.str(*name),
                            Some("transmute" | "transmute_unchecked")
                        ) && op.result.is_some_and(|r| {
                            let rt = self.func.values[r].ty;
                            matches!(table.int_info(rt), Some((_, b)) if b == target_bits)
                                && (target_bits != 64 || self.is_i64_ty(rt))
                        }) => {}
                    OpKind::Drop {
                        glue: rcgjs_object::jir::semantic::DropGlue::None,
                        ..
                    } => {}
                    _ => return false,
                }
            }
        }
        true
    }

    /// `Discriminant(base)` (`rvalue.rs::codegen_discriminant`): the tag when `as_tag`, the
    /// number otherwise, `discr_ty` being the result's integer type.
    pub fn discriminant(
        &mut self,
        ty: TypeId,
        value: Expr,
        discr_ty: TypeId,
        as_tag: bool,
    ) -> Res<Expr> {
        let (setup, mut operands) =
            OperandEvaluation::Materialize.capture(vec![value], |value| self.temp(value));
        let value = self.discriminant_value(
            ty,
            operands.pop().expect("one discriminant operand"),
            discr_ty,
            as_tag,
        )?;
        Ok(Lowered::Value(setup, value)
            .into_expr()
            .expect("operand captures are assignments"))
    }

    fn discriminant_value(
        &self,
        ty: TypeId,
        value: Expr,
        discr_ty: TypeId,
        as_tag: bool,
    ) -> Res<Expr> {
        let table = self.table;
        if table.transparent_field(ty).is_some() {
            // A transparent single-field wrapper struct/single-variant enum has one variant (0),
            // never its wrapped field's discriminant.
            return Ok(jsast::num(0));
        }
        let peeled = table.peeled(ty);
        let Some(repr) = table.enum_repr(peeled) else {
            // Everything else has exactly one variant, whose discriminant is zero.
            return Ok(jsast::num(0));
        };
        let discr_repr = table.int_repr(discr_ty);
        if repr == EnumRepr::State {
            if table.variant_count(peeled) <= 1 {
                if as_tag {
                    if let Some(tag) = value::variant_tag(table, self.interns, peeled, 0) {
                        return Ok(tag);
                    }
                }
                return Ok(value::discriminant_literal(table, peeled, 0, discr_repr));
            }
            if as_tag {
                return Ok(value::tag_expr(repr, value));
            }
            return value::discriminant_number(table, self.interns, peeled, value, discr_repr)
                .ok_or_else(|| decline(OpClass::Rvalue, "discriminant of a non-enum"));
        }
        let variants = table.variants(peeled);
        // A layout with one possible variant (`Variants::Single`) has no tag in the value; the
        // discriminant is that variant's, known at compile time. `ControlFlow<Infallible, T>` is
        // the case that matters: one variant is uninhabited, so the enum has two variants and one
        // layout, and every `?` reaches it. The table says so by `EnumTagLayout::None` (a
        // `Number` enum keeps its discriminant as the value regardless).
        let inhabited: Vec<usize> = variants
            .iter()
            .enumerate()
            .filter(|(_, variant)| {
                !variant
                    .fields
                    .iter()
                    .any(|field| self.is_uninhabited(field.ty))
            })
            .map(|(index, _)| index)
            .collect();
        let untagged = matches!(
            table.get(peeled).map(|d| &d.kind),
            Some(TypeKind::Adt {
                kind: AdtKind::Enum {
                    tag_layout: EnumTagLayout::None,
                    ..
                },
                ..
            }) if !matches!(repr, EnumRepr::Number { .. })
        );
        if inhabited.len() <= 1 || untagged {
            let index = inhabited.first().copied().unwrap_or(0) as u32;
            if as_tag {
                if let Some(tag) = value::variant_tag(table, self.interns, peeled, index) {
                    return Ok(tag);
                }
            }
            return Ok(value::discriminant_literal(
                table, peeled, index, discr_repr,
            ));
        }
        if variants.is_empty() {
            return Ok(jsast::num(0));
        }
        if as_tag {
            return Ok(value::tag_expr(repr, value));
        }
        value::discriminant_number(table, self.interns, peeled, value, discr_repr)
            .ok_or_else(|| decline(OpClass::Rvalue, "discriminant of a non-enum"))
    }

    /// Whether a type is uninhabited (`!` or an enum with no variants), shallowly.
    fn is_uninhabited(&self, ty: TypeId) -> bool {
        value::is_uninhabited(self.table, ty)
    }

    /// `SetDiscriminant`: the statements that change the variant of `place` (of type `ty`).
    pub fn set_discriminant(
        &mut self,
        place: super::place::JsPlace,
        ty: TypeId,
        variant: u32,
    ) -> Res<Vec<jsast::Stmt>> {
        let table = self.table;
        let Some(repr) = table.enum_repr(table.peeled(ty)) else {
            return Err(decline(
                OpClass::Statement,
                "SetDiscriminant of a type that is not an enum",
            ));
        };
        if let Some((none_variant, some_variant, _)) = repr.niche_variants() {
            if variant == some_variant {
                return Ok(Vec::new());
            }
            if variant == none_variant {
                let Some(none_expr) = value::niche_none_expr(table, repr) else {
                    return Err(decline(
                        OpClass::Statement,
                        "SetDiscriminant of a SentinelNiche enum without a sentinel binding",
                    ));
                };
                return self.write_place(place, ty, none_expr);
            }
            return Err(decline(
                OpClass::Statement,
                "SetDiscriminant of an out-of-range niche enum variant",
            ));
        }
        let Some(tag) = value::variant_tag(table, self.interns, ty, variant) else {
            return Err(decline(
                OpClass::Statement,
                "SetDiscriminant of a type that is not an enum",
            ));
        };
        match repr {
            EnumRepr::Tag { fieldless: false }
            | EnumRepr::IntTag { fieldless: false }
            | EnumRepr::State => Ok(vec![jsast::assign_stmt(
                jsast::AssignTarget::member(self.read_place(&place), TAG),
                tag,
            )]),
            EnumRepr::Number { .. }
            | EnumRepr::Tag { fieldless: true }
            | EnumRepr::IntTag { fieldless: true } => self.write_place(place, ty, tag),
            EnumRepr::NullNiche { .. } | EnumRepr::SentinelNiche { .. } => unreachable!(),
        }
    }

    /// The scrutinee value of `ValueId` `v` for `SwitchInt` case spelling.
    #[expect(dead_code, reason = "helper exposed for switch-case lowering tests")]
    pub fn switch_case_value(&self, ty: TypeId, raw: u128) -> Expr {
        value::int_literal(self.table, ty, raw).unwrap_or_else(|| jsast::num(raw as f64))
    }
}

/// Scalar view tag for cross-width multi-byte pointer reinterpretation via
/// `__rt.scale_scalar` / `__rt.unscale_scalar`. Thin pointers on the 32-bit target are
/// 4-byte unsigned words (`"u32"`), which enables `core::any::TypeId::hash`'s
/// `self.data.as_ptr().cast::<u64>().offset(1)` read.
fn reinterp_scalar_kind(table: &TypeTable, ty: TypeId) -> Option<&'static str> {
    match value::kind(table, ty)? {
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W16,
        } => Some("u16"),
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W16,
        } => Some("i16"),
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        } => Some("u32"),
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        } => Some("i32"),
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        } => Some("u64"),
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W64,
        } => Some("i64"),
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W128,
        } => Some("u128"),
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W128,
        } => Some("i128"),
        TypeKind::Float(FloatWidth::F32) => Some("f32"),
        TypeKind::Float(FloatWidth::F64) => Some("f64"),
        TypeKind::Char => Some("u32"),
        TypeKind::RawPointer { pointee, .. } | TypeKind::Reference { pointee, .. }
            if table.get(*pointee).is_some_and(|d| d.layout.is_sized()) =>
        {
            Some("u32")
        }
        TypeKind::FnPtr { .. } => Some("u32"),
        _ => None,
    }
}

enum ByteSplatSource {
    Const(u8),
    Value(ValueId),
}

fn is_byte_array_of_len(table: &TypeTable, ty: TypeId, expected_len: u64) -> bool {
    let peeled = table.peeled(ty);
    matches!(
        value::kind(table, peeled),
        Some(TypeKind::Array { element, length })
            if *length == expected_len
                && matches!(
                    value::kind(table, table.peeled(*element)),
                    Some(TypeKind::Integer {
                        width: IntWidth::W8,
                        ..
                    })
                )
    )
}

fn fold_const_byte_splat_int(byte: u8, bits: u32, signed: bool, int32_only: bool) -> Expr {
    match bits {
        16 => {
            let v = u16::from(byte).wrapping_mul(0x0101);
            if signed {
                jsast::num(f64::from(v as i16))
            } else {
                jsast::num(f64::from(v))
            }
        }
        32 => {
            let v = u32::from(byte).wrapping_mul(0x0101_0101);
            if signed || int32_only {
                jsast::num(f64::from(v as i32))
            } else {
                jsast::num(f64::from(v))
            }
        }
        _ => unreachable!("fold_const_byte_splat_int only supports 16 or 32 bits"),
    }
}

fn fold_dyn_byte_splat_int(x: Expr, bits: u32, signed: bool, int32_only: bool) -> Expr {
    let byte = jsast::binary(jsast::BinOp::BitAnd, x, jsast::num(255));
    match bits {
        16 => {
            let prod = jsast::call(
                jsast::member(jsast::id("Math"), "imul"),
                vec![byte, jsast::num(f64::from(0x0101u32))],
            );
            if signed {
                jsast::binary(
                    jsast::BinOp::Shr,
                    jsast::binary(jsast::BinOp::Shl, prod, jsast::num(16)),
                    jsast::num(16),
                )
            } else {
                prod
            }
        }
        32 => {
            let prod = jsast::call(
                jsast::member(jsast::id("Math"), "imul"),
                vec![byte, jsast::num(f64::from(0x0101_0101u32))],
            );
            if signed || int32_only {
                prod
            } else {
                jsast::u32_wrap(prod)
            }
        }
        _ => unreachable!("fold_dyn_byte_splat_int only supports 16 or 32 bits"),
    }
}

fn extract_syntactic_byte_splat(expr: &Expr, width: u64) -> Option<Expr> {
    let expected_n = jsast::num(width as f64);
    match expr {
        // `new Uint8Array(N)` / `new Int8Array(N)` -> all zeros.
        Expr::New(ctor, args)
            if matches!(args.as_slice(), [jsast::ArgOrElem::Value(arg)] if *arg == expected_n)
                && matches!(ctor.as_ref(), Expr::Ident(id) if id == "Uint8Array" || id == "Int8Array") =>
        {
            Some(jsast::num(0))
        }
        // `new Uint8Array(N).fill(x)` / `new Int8Array(N).fill(x)` / `new Array(N).fill(x)`.
        Expr::Call(callee, args) => {
            let [jsast::ArgOrElem::Value(fill_arg)] = args.as_slice() else {
                return None;
            };
            let Expr::Member(recv, method) = callee.as_ref() else {
                return None;
            };
            if method != "fill" {
                return None;
            }
            let Expr::New(ctor, new_args) = recv.as_ref() else {
                return None;
            };
            if matches!(new_args.as_slice(), [jsast::ArgOrElem::Value(arg)] if *arg == expected_n)
                && matches!(ctor.as_ref(), Expr::Ident(id) if matches!(id.as_str(), "Uint8Array" | "Int8Array" | "Array"))
            {
                Some(fill_arg.clone())
            } else {
                None
            }
        }
        // `[x, x, ...]` with identical pure atoms.
        Expr::Array(elems) if elems.len() == width as usize => {
            let first = elems.first()?.as_value()?;
            if matches!(first, Expr::Ident(_) | Expr::Num(_))
                && elems[1..].iter().all(|e| e.as_value() == Some(first))
            {
                Some(first.clone())
            } else {
                None
            }
        }
        // `($t = x, [$t, $t, ...])` from non-atomic packed repeat.
        Expr::Seq(items) if items.len() == 2 => {
            let Expr::Assign(jsast::AssignTarget::Ident(tmp), rhs) = &items[0] else {
                return None;
            };
            let Expr::Array(elems) = &items[1] else {
                return None;
            };
            if elems.len() == width as usize
                && elems
                    .iter()
                    .all(|e| matches!(e, jsast::ArgOrElem::Value(Expr::Ident(id)) if id == tmp))
            {
                Some((**rhs).clone())
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Whether `expr` is a pure, cheap atomic expression safe to repeat directly in a packed
/// JavaScript array literal `[v, v, ...]` without introducing a temp or code bloat.
fn is_cheap_repeat_atom(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Num(_)
            | Expr::RawNum(_)
            | Expr::BigInt(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::Undefined
            | Expr::Ident(_)
    ) || matches!(expr, Expr::Str(s) if s.len() <= 16)
}

/// Returns `(ctor_name, is_float)` when `element_ty` (unwrapping transparent wrappers and
/// transparent unions such as `MaybeUninit<T>` of identical byte size) has a TypedArray-eligible
/// scalar JS representation.
pub(super) fn typed_array_ctor(
    table: &TypeTable,
    element_ty: TypeId,
) -> Option<(&'static str, bool)> {
    let peeled = table.peeled(element_ty);
    if value::size_of(table, element_ty)? != value::size_of(table, peeled)? {
        return None;
    }
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        }) => Some(("Uint8Array", false)),
        Some(TypeKind::Integer {
            signed: true,
            width: IntWidth::W8,
        }) => Some(("Int8Array", false)),
        Some(TypeKind::Integer {
            signed: false,
            width: IntWidth::W16,
        }) => Some(("Uint16Array", false)),
        Some(TypeKind::Integer {
            signed: true,
            width: IntWidth::W16,
        }) => Some(("Int16Array", false)),
        Some(TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        }) => Some(("Uint32Array", false)),
        Some(TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        }) => Some(("Int32Array", false)),
        Some(TypeKind::Float(FloatWidth::F32)) => Some(("Float32Array", true)),
        Some(TypeKind::Float(FloatWidth::F64)) => Some(("Float64Array", true)),
        _ => None,
    }
}

/// Whether `element` initializes every lane of a newly constructed JS TypedArray to all-zero bits
/// (so `new <TypedArray>(N)` needs no `.fill(...)`).
///
/// For `Float32Array`/`Float64Array`, `-0.0` is NOT treated as zero because its sign bit differs
/// from `+0.0`. For transparent unions (`MaybeUninit<T>`), `undefined` / pure `void ...` represents
/// uninitialized storage, for which TypedArray's spec-guaranteed zero fill is sound.
fn is_typed_array_zero_elem(element: &Expr, is_float: bool, crosses_union: bool) -> bool {
    if matches!(element, Expr::Num(n) if *n == 0.0 && (!is_float || n.is_sign_positive()))
        || matches!(element, Expr::RawNum(s) if s == "0")
    {
        return true;
    }
    if !is_float
        && matches!(
            element,
            Expr::Unary(jsast::UnOp::Neg, inner)
                if matches!(inner.as_ref(), Expr::Num(n) if *n == 0.0)
                    || matches!(inner.as_ref(), Expr::RawNum(s) if s == "0")
        )
    {
        return true;
    }
    if crosses_union {
        if matches!(element, Expr::Undefined) {
            return true;
        }
        if matches!(
            element,
            Expr::Unary(jsast::UnOp::Void, inner)
                if super::ast_util::is_side_effect_free_expr(inner)
        ) {
            return true;
        }
    }
    false
}

/// Rounds to `f32` precision if `ty` is `f32`.
fn float_round(table: &rcgjs_object::jir::types::TypeTable, ty: TypeId, value: Expr) -> Expr {
    match value::float_bits(table, ty) {
        Some(32) => jsast::fround(value),
        _ => value,
    }
}

/// Unused marker to keep `ValueId` imported for the doc references above.
fn _value_id(_: ValueId) {}

#[cfg(test)]
mod tests {
    use super::*;
    use rcgjs_object::jir::interns::Interns;
    use rcgjs_object::jir::semantic::DefinitionId;
    use rcgjs_object::jir::types::{
        FieldDescriptor, IntFacts, JsFacts, LayoutFacts, TransparentField, TypeDescriptor,
    };

    fn scalar_desc(
        id: u128,
        kind: TypeKind,
        size: u64,
        int: Option<(bool, u32)>,
    ) -> TypeDescriptor {
        let tid = TypeId(id);
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                int: int.map(|(signed, bits)| IntFacts {
                    signed,
                    width: IntWidth::from_bits(bits).unwrap(),
                }),
                is_indirect: false,
                needs_clone: false,
                peeled: tid,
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

    fn maybe_uninit_desc(
        id: u128,
        inner: TypeId,
        size: u64,
        interns: &mut Interns,
    ) -> TypeDescriptor {
        let name = interns.intern_str("MaybeUninit");
        let tid = TypeId(id);
        TypeDescriptor {
            id: tid,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id as u64,
                },
                args: vec![inner],
                kind: rcgjs_object::jir::types::AdtKind::Union {
                    name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: inner,
                        offset: 0,
                    }],
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                peeled: inner,
                transparent: Some(TransparentField {
                    field: 0,
                    ty: inner,
                }),
                crosses_transparent_union: true,
                enum_repr: None,
                unsized_tail: None,
                byte_element: size == 1,
                pointer_form: None,
                fields: Vec::new(),
            },
        }
    }

    #[test]
    fn typed_array_ctor_unwraps_maybe_uninit_scalars_and_checks_size_and_zero_elem() {
        let mut interns = Interns::default();
        let t_u8 = TypeId(1);
        let t_f64 = TypeId(2);
        let t_bool = TypeId(3);
        let t_mu_u8 = TypeId(4);
        let t_mu_f64 = TypeId(5);
        let t_mu_bool = TypeId(6);
        let t_padded_u8 = TypeId(7);

        let mut table = TypeTable::new();
        table.insert(scalar_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            1,
            Some((false, 8)),
        ));
        table.insert(scalar_desc(
            2,
            TypeKind::Float(rcgjs_object::jir::types::FloatWidth::F64),
            8,
            None,
        ));
        table.insert(scalar_desc(3, TypeKind::Bool, 1, None));
        table.insert(maybe_uninit_desc(4, t_u8, 1, &mut interns));
        table.insert(maybe_uninit_desc(5, t_f64, 8, &mut interns));
        table.insert(maybe_uninit_desc(6, t_bool, 1, &mut interns));
        table.insert(maybe_uninit_desc(7, t_u8, 2, &mut interns));

        assert_eq!(typed_array_ctor(&table, t_u8), Some(("Uint8Array", false)));
        assert_eq!(
            typed_array_ctor(&table, t_mu_u8),
            Some(("Uint8Array", false))
        );
        assert_eq!(
            typed_array_ctor(&table, t_mu_f64),
            Some(("Float64Array", true))
        );
        assert_eq!(typed_array_ctor(&table, t_mu_bool), None);
        assert_eq!(
            typed_array_ctor(&table, t_padded_u8),
            None,
            "size mismatch between wrapper and peeled scalar must not use TypedArray"
        );

        assert!(is_typed_array_zero_elem(&Expr::Num(0.0), false, false));
        assert!(is_typed_array_zero_elem(&Expr::Num(-0.0), false, false));
        assert!(!is_typed_array_zero_elem(&Expr::Num(-0.0), true, false));
        assert!(is_typed_array_zero_elem(&Expr::Num(0.0), true, false));
        assert!(is_typed_array_zero_elem(&Expr::Undefined, false, true));
        assert!(is_typed_array_zero_elem(&Expr::Undefined, true, true));
        assert!(!is_typed_array_zero_elem(&Expr::Undefined, true, false));
        assert!(is_typed_array_zero_elem(
            &Expr::Unary(jsast::UnOp::Void, Box::new(Expr::Num(0.0))),
            false,
            true
        ));
        assert!(!is_typed_array_zero_elem(&Expr::Num(1.0), false, true));
    }

    #[test]
    fn repeat_and_aggregate_emit_typed_arrays_for_maybe_uninit_and_splats() {
        use crate::lower::js::ItemSummary;
        use crate::lower::plan::Plan;
        use crate::opts::{Opts, Profile};
        use mires_jir_ssa::repr::{Func, RBlock, RTerm};
        use rcgjs_object::item::JsName;
        use rcgjs_object::jir::semantic::{AbiSignature, ItemId, Signature};

        let mut interns = Interns::default();
        let t_u8 = TypeId(1);
        let t_f64 = TypeId(2);
        let t_bool = TypeId(3);
        let t_mu_u8 = TypeId(4);
        let t_mu_f64 = TypeId(5);
        let t_arr_u8_8 = TypeId(6);
        let t_arr_mu_u8_8 = TypeId(7);
        let t_pair = TypeId(8);

        let mut table = TypeTable::new();
        table.insert(scalar_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            1,
            Some((false, 8)),
        ));
        table.insert(scalar_desc(
            2,
            TypeKind::Float(rcgjs_object::jir::types::FloatWidth::F64),
            8,
            None,
        ));
        table.insert(scalar_desc(3, TypeKind::Bool, 1, None));
        table.insert(maybe_uninit_desc(4, t_u8, 1, &mut interns));
        table.insert(maybe_uninit_desc(5, t_f64, 8, &mut interns));
        table.insert(scalar_desc(
            6,
            TypeKind::Array {
                element: t_u8,
                length: 8,
            },
            8,
            None,
        ));
        table.insert(scalar_desc(
            7,
            TypeKind::Array {
                element: t_mu_u8,
                length: 8,
            },
            8,
            None,
        ));
        let mut pair_desc = scalar_desc(8, TypeKind::Tuple(vec![t_u8, t_u8]), 2, None);
        pair_desc.js.is_indirect = true;
        pair_desc.js.needs_clone = true;
        table.insert(pair_desc);

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: t_u8,
                abi: AbiSignature::default(),
            },
            values: IndexVec::new(),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
        };
        let plan = Plan::default();
        let summary = ItemSummary::synthetic_available(JsName::from("f"), None);
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });
        let mut cx = JsCx::new(&func, &plan, &table, &interns, &opts, &summary, None);

        // `[MaybeUninit::<u8>::uninit(); 40]` -> `new Uint8Array(40)` (zero Proxy allocs in itoa).
        let mu_repeat = cx.repeat(t_mu_u8, Expr::Undefined, 40, true);
        assert_eq!(jsast::expr_to_string(&mu_repeat), "new Uint8Array(40)");

        // `[MaybeUninit::<f64>::uninit(); 8]` -> `new Float64Array(8)`.
        let mu_f64_repeat = cx.repeat(t_mu_f64, Expr::Undefined, 8, true);
        assert_eq!(jsast::expr_to_string(&mu_f64_repeat), "new Float64Array(8)");

        // `[0u8; 8]` -> `new Uint8Array(8)` (omits `.fill(0)`).
        let zero_repeat = cx.repeat(t_u8, Expr::Num(0.0), 8, true);
        assert_eq!(jsast::expr_to_string(&zero_repeat), "new Uint8Array(8)");

        // `[b; 8]` -> `new Uint8Array(8).fill(b)`.
        let splat_repeat = cx.repeat(t_u8, jsast::id("b"), 8, false);
        assert_eq!(
            jsast::expr_to_string(&splat_repeat),
            "new Uint8Array(8).fill(b)"
        );

        // `[-0.0f64; 8]` preserves sign bit with `.fill(-0)`.
        let neg_zero_f64 = cx.repeat(t_f64, Expr::Num(-0.0), 8, true);
        assert_eq!(
            jsast::expr_to_string(&neg_zero_f64),
            "new Float64Array(8).fill(-0)"
        );

        // `[false; 8]` stays plain JS Array and emits a packed literal (no `HOLEY_ELEMENTS`).
        let bool_repeat = cx.repeat(t_bool, Expr::Bool(false), 8, true);
        assert_eq!(
            jsast::expr_to_string(&bool_repeat),
            "[false, false, false, false, false, false, false, false]"
        );

        // `count == 0` emits `[]` (preserving non-droppable side effects).
        assert_eq!(
            jsast::expr_to_string(&cx.repeat(t_bool, Expr::Bool(true), 0, true)),
            "[]"
        );
        assert_eq!(
            jsast::expr_to_string(&cx.repeat(
                t_bool,
                jsast::call(jsast::id("mk"), vec![]),
                0,
                false
            )),
            "mk(), []"
        );

        // Non-atomic `count <= 16` binds once to a temp then emits a packed literal.
        let non_atomic = cx.repeat(t_bool, jsast::call(jsast::id("mk"), vec![]), 3, false);
        assert_eq!(
            jsast::expr_to_string(&non_atomic),
            "$t0 = mk(), [$t0, $t0, $t0]"
        );

        // Non-TA `16 < count <= 256` uses `__rt.arr_repeat`; `count > 256` falls back to `new Array`.
        assert_eq!(
            jsast::expr_to_string(&cx.repeat(t_bool, Expr::Bool(false), 32, true)),
            "__rt.arr_repeat(32, false)"
        );
        assert_eq!(
            jsast::expr_to_string(&cx.repeat(t_bool, Expr::Bool(false), 300, true)),
            "new Array(300).fill(false)"
        );

        // `bool as u8` under optimized mode emits ternary `cond ? 1 : 0` (no oddball `| 0`).
        let bool_cast = cx
            .int_to_int(t_bool, t_u8, jsast::id("flag"), false, false)
            .unwrap();
        assert_eq!(jsast::expr_to_string(&bool_cast), "flag ? 1 : 0");

        // `needs_clone` repeat: `count == 0` -> `[]`, `count <= 4` -> inline literal, `count > 4` -> `__rt.arr_repeat_fn`.
        let pair_lit = jsast::array(vec![jsast::num(1), jsast::num(2)]);
        assert_eq!(
            jsast::expr_to_string(&cx.repeat(t_pair, pair_lit.clone(), 0, true)),
            "[]"
        );
        assert_eq!(
            jsast::expr_to_string(&cx.repeat(t_pair, pair_lit.clone(), 3, true)),
            "[[1, 2], [1, 2], [1, 2]]"
        );
        assert_eq!(
            jsast::expr_to_string(&cx.repeat(t_pair, pair_lit, 6, true)),
            "__rt.arr_repeat_fn(6, () => [1, 2])"
        );
        let non_const_clone_small = jsast::expr_to_string(&cx.repeat(
            t_pair,
            jsast::call(jsast::id("mk"), vec![]),
            3,
            false,
        ));
        assert!(
            non_const_clone_small.contains("mk()")
                && !non_const_clone_small.contains("Array.from")
                && !non_const_clone_small.contains("=>"),
            "small needs_clone repeat must unroll without closure/Array.from: {non_const_clone_small}"
        );
        let non_const_clone_big = jsast::expr_to_string(&cx.repeat(
            t_pair,
            jsast::call(jsast::id("mk"), vec![]),
            6,
            false,
        ));
        assert!(
            non_const_clone_big.contains("mk()")
                && non_const_clone_big.contains("__rt.arr_repeat_fn(6, () =>"),
            "large needs_clone repeat must use __rt.arr_repeat_fn: {non_const_clone_big}"
        );

        // Aggregate `[b, b, b, b, b, b, b, b]` -> `new Uint8Array(8).fill(b)`.
        let agg_splat = cx
            .aggregate(t_arr_u8_8, 0, None, vec![jsast::id("b"); 8], None)
            .unwrap();
        assert_eq!(
            jsast::expr_to_string(&agg_splat),
            "new Uint8Array(8).fill(b)"
        );

        // Aggregate `[MaybeUninit::uninit(); 8]` -> `new Uint8Array(8)`.
        let agg_mu_uninit = cx
            .aggregate(t_arr_mu_u8_8, 0, None, vec![Expr::Undefined; 8], None)
            .unwrap();
        assert_eq!(jsast::expr_to_string(&agg_mu_uninit), "new Uint8Array(8)");

        // Heterogeneous aggregate stays plain array literal (no double allocation).
        let agg_het = cx
            .aggregate(
                t_arr_u8_8,
                0,
                None,
                (0..8).map(|i| Expr::Num(f64::from(i))).collect(),
                None,
            )
            .unwrap();
        assert_eq!(jsast::expr_to_string(&agg_het), "[0, 1, 2, 3, 4, 5, 6, 7]");
    }

    #[test]
    fn byte_splat_repeat_folds_to_imul_i64_pair_u32_u16_and_executes_in_node() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::lower::js::{host, unsize, ItemSummary};
        use crate::lower::{LowerInput, NestedClone};
        use crate::opts::{Opts, Profile};
        use mires_jir_ssa::repr::{Carrier, Func, Op, RBlock, RTerm, ValueDef};
        use rcgjs_object::item::JsName;
        use rcgjs_object::jir::origin::OriginId;
        use rcgjs_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, FnBody, ItemId, Signature,
        };

        let mut interns = Interns::default();
        let t_u8 = TypeId(1);
        let t_u16 = TypeId(2);
        let t_u32 = TypeId(3);
        let t_u64 = TypeId(4);
        let t_arr2 = TypeId(5);
        let t_arr4 = TypeId(6);
        let t_arr8 = TypeId(7);

        interns.types.insert(scalar_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            1,
            Some((false, 8)),
        ));
        interns.types.insert(scalar_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W16,
            },
            2,
            Some((false, 16)),
        ));
        interns.types.insert(scalar_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            4,
            Some((false, 32)),
        ));
        let mut u64_d = scalar_desc(
            4,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W64,
            },
            8,
            Some((false, 64)),
        );
        u64_d.js.int = Some(IntFacts {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W64,
        });
        interns.types.insert(u64_d);
        for (id, len) in [(5, 2u64), (6, 4u64), (7, 8u64)] {
            let mut d = scalar_desc(
                id,
                TypeKind::Array {
                    element: t_u8,
                    length: len,
                },
                len,
                None,
            );
            d.js.is_indirect = true;
            interns.types.insert(d);
        }

        let lower_fn = |name: &str, func: &Func| -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let js_name = JsName::new(name.to_owned());
            let opts = Opts::from_link(crate::opts::LinkOpts {
                optimizer: crate::opts::OptimizerConfig::on(),
                profile: Some(Profile::ReleaseSpeed),
                ..crate::opts::LinkOpts::default()
            });
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: &body,
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                phase: crate::lower::LoweringPhase::CostTrial { abi: None },
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                heap: None,
                nested_clone: NestedClone::default(),
                str_repr: crate::lower::StrWireRepr::from_opts(&opts),
                track_panic_unwind: false,
            };
            let verified = func
                .clone()
                .into_verified_carriers::<crate::jir::repr::AnyStage>(
                    input.table,
                    crate::opt::observed_carriers(func),
                )
                .expect("valid test func");
            jsast::stmt_to_string(
                &crate::lower::lower_func(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };
        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let mk_op = |result: Option<u32>, kind: OpKind| Op {
            result: result.map(ValueId),
            origin: OriginId(0),
            kind,
        };
        let mk_splat_fn = |hash: u64, arr_ty: TypeId, len: u64, out_ty: TypeId| Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![t_u8],
                result: out_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![vdef(t_u8), vdef(arr_ty), vdef(out_ty)]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    mk_op(
                        Some(1),
                        OpKind::Repeat {
                            v: ValueId(0),
                            count: len,
                        },
                    ),
                    mk_op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(1),
                            from: arr_ty,
                            to: out_ty,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(2))),
            }]),
        };

        let js_u64 = lower_fn("splat_u64", &mk_splat_fn(101, t_arr8, 8, t_u64));
        let js_u32 = lower_fn("splat_u32", &mk_splat_fn(102, t_arr4, 4, t_u32));
        let js_u16 = lower_fn("splat_u16", &mk_splat_fn(103, t_arr2, 2, t_u16));
        assert!(
            js_u64.contains("Math.imul") && !js_u64.contains("Uint8Array"),
            "u64 splat must fold to Math.imul without Uint8Array: {js_u64}"
        );
        assert!(
            js_u32.contains("Math.imul") && !js_u32.contains("Uint8Array"),
            "u32 splat must fold to Math.imul without Uint8Array: {js_u32}"
        );
        assert!(
            js_u16.contains("Math.imul") && !js_u16.contains("Uint8Array"),
            "u16 splat must fold to Math.imul without Uint8Array: {js_u16}"
        );

        // Fail-closed: if the `[u8; 8]` repeat escapes (returned directly), Uint8Array is kept!
        let f_escape = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 104,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![t_u8],
                result: t_arr8,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![vdef(t_u8), vdef(t_arr8)]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![mk_op(
                    Some(1),
                    OpKind::Repeat {
                        v: ValueId(0),
                        count: 8,
                    },
                )],
                term: RTerm::Return(Some(ValueId(1))),
            }]),
        };
        let js_escape = lower_fn("splat_escape", &f_escape);
        assert!(
            js_escape.contains("new Uint8Array(8).fill("),
            "escaping repeat must keep Uint8Array allocation: {js_escape}"
        );

        let script = format!(
            "{js_u64}\n{js_u32}\n{js_u16}\n\
             for (const x of [0, 1, 0x7f, 0x80, 0xab, 0xff]) {{\n\
               const bx = BigInt(x);\n\
               const exp64 = bx * 0x0101010101010101n;\n\
               if (splat_u64(x) !== exp64) throw new Error('u64 ' + x + ': ' + splat_u64(x));\n\
               const exp32 = (Math.imul(x, 0x01010101) >>> 0);\n\
               if (splat_u32(x) !== exp32) throw new Error('u32 ' + x + ': ' + splat_u32(x));\n\
               const exp16 = x * 0x0101;\n\
               if (splat_u16(x) !== exp16) throw new Error('u16 ' + x + ': ' + splat_u16(x));\n\
             }}\n\
             console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "MIR regression suite verifying mutated [0u8; 8]/[0u8; 4] repeats and aggregates never fold to constant 0"
    )]
    fn mutated_byte_repeat_and_aggregate_do_not_fold_as_splat() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::lower::js::{host, unsize, ItemSummary};
        use crate::lower::{LowerInput, NestedClone};
        use crate::opts::{Opts, Profile};
        use mires_jir_ssa::repr::{Carrier, Func, Op, Proj, RBlock, RTerm, Root, ValueDef};
        use rcgjs_object::item::JsName;
        use rcgjs_object::jir::origin::OriginId;
        use rcgjs_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, ConstTree, FnBody, ItemId, Signature,
        };

        let mut interns = Interns::default();
        let t_u8 = TypeId(1);
        let t_u32 = TypeId(2);
        let t_u64 = TypeId(3);
        let t_arr4 = TypeId(4);
        let t_arr8 = TypeId(5);
        let t_mut_u8 = TypeId(6);

        interns.types.insert(scalar_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            1,
            Some((false, 8)),
        ));
        interns.types.insert(scalar_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            4,
            Some((false, 32)),
        ));
        let mut u64_d = scalar_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W64,
            },
            8,
            Some((false, 64)),
        );
        u64_d.js.int = Some(IntFacts {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W64,
        });
        interns.types.insert(u64_d);
        for (id, len) in [(4, 4u64), (5, 8u64)] {
            let mut d = scalar_desc(
                id,
                TypeKind::Array {
                    element: t_u8,
                    length: len,
                },
                len,
                None,
            );
            d.js.is_indirect = true;
            interns.types.insert(d);
        }
        let mut ref_u8 = scalar_desc(
            6,
            TypeKind::Reference {
                pointee: t_u8,
                mutable: true,
            },
            4,
            None,
        );
        ref_u8.js.pointer_form = Some(rcgjs_object::jir::types::PointerForm::Slot);
        interns.types.insert(ref_u8);

        let lower_fn = |name: &str, func: &Func| -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let js_name = JsName::new(name.to_owned());
            let opts = Opts::from_link(crate::opts::LinkOpts {
                optimizer: crate::opts::OptimizerConfig::on(),
                profile: Some(Profile::ReleaseSpeed),
                ..crate::opts::LinkOpts::default()
            });
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: &body,
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                phase: crate::lower::LoweringPhase::CostTrial { abi: None },
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                heap: None,
                nested_clone: NestedClone::default(),
                str_repr: crate::lower::StrWireRepr::from_opts(&opts),
                track_panic_unwind: false,
            };
            let verified = func
                .clone()
                .into_verified_carriers::<crate::jir::repr::AnyStage>(
                    input.table,
                    crate::opt::observed_carriers(func),
                )
                .expect("valid test func");
            jsast::stmt_to_string(
                &crate::lower::lower_func(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };
        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let mk_op = |result: Option<u32>, kind: OpKind| Op {
            result: result.map(ValueId),
            origin: OriginId(0),
            kind,
        };

        // 1. MIRES-ECO-001 / 029 / 030: `let mut buf = [0u8; 8]; buf[0] = x; u64::from_ne_bytes(buf)`.
        let mk_mutated_repeat = |hash: u64, arr_ty: TypeId, len: u64, out_ty: TypeId| Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![t_u8],
                result: out_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(t_u8),     // 0: param x
                vdef(t_u8),     // 1: const 0u8
                vdef(arr_ty),   // 2: [0u8; N]
                vdef(t_mut_u8), // 3: &mut buf[0]
                vdef(arr_ty),   // 4: Move(buf)
                vdef(out_ty),   // 5: transmute(buf)
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    mk_op(
                        Some(1),
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
                    ),
                    mk_op(
                        Some(2),
                        OpKind::Repeat {
                            v: ValueId(1),
                            count: len,
                        },
                    ),
                    mk_op(
                        Some(3),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(2)),
                            path: vec![Proj::ConstantIndex {
                                offset: 0,
                                min_length: len,
                                from_end: false,
                            }],
                            mutable: true,
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::StoreThrough {
                            ptr: ValueId(3),
                            v: ValueId(0),
                        },
                    ),
                    mk_op(Some(4), OpKind::Move(ValueId(2))),
                    mk_op(
                        Some(5),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(4),
                            from: arr_ty,
                            to: out_ty,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(5))),
            }]),
        };

        // 2. Mutation through a `Move` alias: `m = Move(buf); m[0] = x; c = Copy(m); transmute(c)`.
        let f_move_alias = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 203,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![t_u8],
                result: t_u64,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(t_u8),     // 0: param x
                vdef(t_u8),     // 1: const 0u8
                vdef(t_arr8),   // 2: [0u8; 8]
                vdef(t_arr8),   // 3: Move(2)
                vdef(t_mut_u8), // 4: &mut v3[0]
                vdef(t_arr8),   // 5: Copy(3)
                vdef(t_u64),    // 6: transmute(5)
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    mk_op(
                        Some(1),
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
                    ),
                    mk_op(
                        Some(2),
                        OpKind::Repeat {
                            v: ValueId(1),
                            count: 8,
                        },
                    ),
                    mk_op(Some(3), OpKind::Move(ValueId(2))),
                    mk_op(
                        Some(4),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(3)),
                            path: vec![Proj::ConstantIndex {
                                offset: 0,
                                min_length: 8,
                                from_end: false,
                            }],
                            mutable: true,
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::StoreThrough {
                            ptr: ValueId(4),
                            v: ValueId(0),
                        },
                    ),
                    mk_op(Some(5), OpKind::Copy(ValueId(3))),
                    mk_op(
                        Some(6),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(5),
                            from: t_arr8,
                            to: t_u64,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(6))),
            }]),
        };

        // 3. Homogeneous `Aggregate([0; 8])` mutated before `Transmute` to `u64`.
        let f_mutated_agg = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 204,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![t_u8],
                result: t_u64,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(t_u8),     // 0: param x
                vdef(t_u8),     // 1: const 0u8
                vdef(t_arr8),   // 2: [0,0,0,0,0,0,0,0]
                vdef(t_mut_u8), // 3: &mut v2[0]
                vdef(t_u64),    // 4: transmute(2)
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    mk_op(
                        Some(1),
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
                    ),
                    mk_op(
                        Some(2),
                        OpKind::Aggregate {
                            ty: t_arr8,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(1); 8],
                        },
                    ),
                    mk_op(
                        Some(3),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(2)),
                            path: vec![Proj::ConstantIndex {
                                offset: 0,
                                min_length: 8,
                                from_end: false,
                            }],
                            mutable: true,
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::StoreThrough {
                            ptr: ValueId(3),
                            v: ValueId(0),
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(2),
                            from: t_arr8,
                            to: t_u64,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(4))),
            }]),
        };

        let js_u64 = lower_fn("mut_u64", &mk_mutated_repeat(201, t_arr8, 8, t_u64));
        let js_u32 = lower_fn("mut_u32", &mk_mutated_repeat(202, t_arr4, 4, t_u32));
        let js_alias = lower_fn("mut_alias_u64", &f_move_alias);
        let js_agg = lower_fn("mut_agg_u64", &f_mutated_agg);

        let script = format!(
            "{js_u64}\n{js_u32}\n{js_alias}\n{js_agg}\n\
             for (const x of [0, 1, 42, 0x7f, 0x80, 0xff]) {{\n\
               if (mut_u64(x) !== BigInt(x)) throw new Error('mut_u64(' + x + ')=' + mut_u64(x));\n\
               if (mut_u32(x) !== x) throw new Error('mut_u32(' + x + ')=' + mut_u32(x));\n\
               if (mut_alias_u64(x) !== BigInt(x)) throw new Error('mut_alias_u64(' + x + ')=' + mut_alias_u64(x));\n\
               if (mut_agg_u64(x) !== BigInt(x)) throw new Error('mut_agg_u64(' + x + ')=' + mut_agg_u64(x));\n\
             }}\n\
             console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "mutated byte splat regression failed:\n{}\n{}\nJS:\n{js_u64}\n{js_u32}\n{js_alias}\n{js_agg}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    fn u8_const_div_rem_uses_exact_multiply_shift() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::lower::js::{host, unsize, ItemSummary};
        use crate::lower::{LowerInput, NestedClone};
        use crate::opts::{Opts, Profile};
        use mires_jir_ssa::repr::{Carrier, Func, Op, RBlock, RTerm, ValueDef};
        use rcgjs_object::item::JsName;
        use rcgjs_object::jir::origin::OriginId;
        use rcgjs_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, ConstTree, FnBody, ItemId, Signature,
        };

        let mut interns = Interns::default();
        let t_u8 = TypeId(1);
        interns.types.insert(scalar_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            1,
            Some((false, 8)),
        ));

        let lower_fn = |name: &str, func: &Func| -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let js_name = JsName::new(name.to_owned());
            let opts = Opts::from_link(crate::opts::LinkOpts {
                optimizer: crate::opts::OptimizerConfig::on(),
                profile: Some(Profile::ReleaseSpeed),
                ..crate::opts::LinkOpts::default()
            });
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: &body,
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                phase: crate::lower::LoweringPhase::CostTrial { abi: None },
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                heap: None,
                nested_clone: NestedClone::default(),
                str_repr: crate::lower::StrWireRepr::from_opts(&opts),
                track_panic_unwind: false,
            };
            let verified = func
                .clone()
                .into_verified_carriers::<crate::jir::repr::AnyStage>(
                    input.table,
                    crate::opt::observed_carriers(func),
                )
                .expect("valid test func");
            jsast::stmt_to_string(
                &crate::lower::lower_func(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };
        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let mk_op = |result: Option<u32>, kind: OpKind| Op {
            result: result.map(ValueId),
            origin: OriginId(0),
            kind,
        };
        let make_fn = |hash: u64, op: BinaryOp, divisor: u8| Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![t_u8],
                result: t_u8,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![vdef(t_u8), vdef(t_u8), vdef(t_u8)]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    mk_op(
                        Some(1),
                        OpKind::Const(ConstTree::Scalar {
                            bits: u128::from(divisor),
                            bytes: 1,
                        }),
                    ),
                    mk_op(
                        Some(2),
                        OpKind::Binary {
                            op,
                            l: ValueId(0),
                            r: ValueId(1),
                            ty: t_u8,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(2))),
            }]),
        };

        let js_div = lower_fn("div10", &make_fn(101, BinaryOp::Div, 10));
        let js_rem = lower_fn("rem10", &make_fn(102, BinaryOp::Rem, 10));
        assert!(
            js_div.contains("6554") && js_div.contains(">>> 16") && !js_div.contains(" / "),
            "expected u8 / 10 to lower via multiply-shift (x * 6554 >>> 16):\n{js_div}"
        );
        assert!(
            js_rem.contains("6554") && js_rem.contains(">>> 16") && !js_rem.contains(" % "),
            "expected u8 % 10 to lower via multiply-shift:\n{js_rem}"
        );

        // Exhaustive verification of the Granlund-Montgomery formula across all u8 x and c in 3..=255.
        for c in 3u32..=255 {
            let m = 65536u32.div_ceil(c);
            for x in 0u32..=255 {
                let q = (x * m) >> 16;
                let r = x - q * c;
                assert_eq!(q, x / c, "div mismatch for {x} / {c}");
                assert_eq!(r, x % c, "rem mismatch for {x} % {c}");
            }
        }
    }

    #[test]
    fn empty_slice_fatten_eliminates_fallback_and_hoists_shared_const() {
        use crate::lower::js::{host, ItemSummary, Plan, ProgramPlans};
        use crate::opts::{Opts, Profile};
        use mires_jir_ssa::repr::{Func, RBlock, RTerm};
        use rcgjs_object::item::JsName;
        use rcgjs_object::jir::semantic::{AbiSignature, ItemId, Signature};

        let interns = Interns::default();
        let t_u8 = TypeId(1);
        let t_arr0 = TypeId(2);
        let t_slice_u8 = TypeId(3);
        let t_over = TypeId(4);
        let t_arr0_over = TypeId(5);
        let t_slice_over = TypeId(6);
        let t_zst = TypeId(7);
        let t_arr0_zst = TypeId(8);
        let t_slice_zst = TypeId(9);

        let mut table = TypeTable::new();
        table.insert(scalar_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            1,
            Some((false, 8)),
        ));
        table.insert(scalar_desc(
            2,
            TypeKind::Array {
                element: t_u8,
                length: 0,
            },
            0,
            None,
        ));
        table.insert(scalar_desc(3, TypeKind::Slice(t_u8), 0, None));
        let mut over = scalar_desc(4, TypeKind::Tuple(Vec::new()), 0, None);
        over.layout = LayoutFacts::sized(0, std::num::NonZeroU64::new(32).unwrap());
        table.insert(over);
        table.insert(scalar_desc(
            5,
            TypeKind::Array {
                element: t_over,
                length: 0,
            },
            0,
            None,
        ));
        table.insert(scalar_desc(6, TypeKind::Slice(t_over), 0, None));
        let mut zst = scalar_desc(7, TypeKind::Tuple(Vec::new()), 0, None);
        zst.layout = LayoutFacts::zst();
        table.insert(zst);
        table.insert(scalar_desc(
            8,
            TypeKind::Array {
                element: t_zst,
                length: 0,
            },
            0,
            None,
        ));
        table.insert(scalar_desc(9, TypeKind::Slice(t_zst), 0, None));

        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 201,
            },
            instantiation: 1,
        };
        let func = Func {
            item: item_id,
            sig: Signature {
                arguments: Vec::new(),
                result: t_u8,
                abi: AbiSignature::default(),
            },
            values: IndexVec::new(),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
        };
        let plan = Plan::default();
        let summary = ItemSummary::synthetic_available(JsName::from("f"), None);
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });

        // Non-linked mode: eliminates `[] || []` redundant fallback.
        let mut cx = JsCx::new(&func, &plan, &table, &interns, &opts, &summary, None);
        assert_eq!(
            jsast::expr_to_string(
                &cx.fatten(jsast::array(Vec::new()), t_arr0, t_slice_u8, false)
                    .unwrap()
            ),
            "{ $b: [], $o: 0, $l: 0 }"
        );
        assert_eq!(
            jsast::expr_to_string(
                &cx.fatten(Expr::Undefined, t_arr0, t_slice_u8, false)
                    .unwrap()
            ),
            "{ $b: [], $o: 0, $l: 0 }"
        );
        assert_eq!(
            jsast::expr_to_string(
                &cx.fatten(jsast::id("p"), t_arr0, t_slice_u8, false)
                    .unwrap()
            ),
            "__rt.unwindow_slice(p, 0)"
        );
        assert_eq!(
            jsast::expr_to_string(
                &cx.fatten(jsast::id("p"), t_arr0_zst, t_slice_zst, false)
                    .unwrap()
            ),
            "{ $b: p || [], $o: 0, $l: 0 }"
        );

        // Linked optimized mode: hoists shared `$es_esl` / `$es_ebuf` when `align <= 16`.
        let mut items = host::ItemIndex::new();
        items.insert(
            item_id,
            host::ItemEntry {
                name: "f".to_owned(),
                params: Some(0),
                result: Some(t_u8),
                arguments: Vec::new(),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let mut cx_linked = JsCx::with_plans(
            &func,
            &plan,
            &table,
            &interns,
            &opts,
            &summary,
            ProgramPlans {
                items: &items,
                ..ProgramPlans::default()
            },
        );
        assert_eq!(
            jsast::expr_to_string(
                &cx_linked
                    .fatten(jsast::array(Vec::new()), t_arr0, t_slice_u8, false)
                    .unwrap()
            ),
            "$es_esl"
        );
        assert_eq!(
            jsast::expr_to_string(
                &cx_linked
                    .fatten(jsast::id("p"), t_arr0, t_slice_u8, false)
                    .unwrap()
            ),
            "__rt.unwindow_slice(p, 0)"
        );
        assert_eq!(
            jsast::expr_to_string(
                &cx_linked
                    .fatten(jsast::id("p"), t_arr0_zst, t_slice_zst, false)
                    .unwrap()
            ),
            "{ $b: p || $es_ebuf, $o: 0, $l: 0 }"
        );
        assert!(cx_linked.state.hoisted_consts.contains_key("$es_esl"));
        assert!(cx_linked.state.hoisted_consts.contains_key("$es_ebuf"));
        // Overaligned empty slice (align = 32 > 16) must not share `$es_esl`.
        assert_eq!(
            jsast::expr_to_string(
                &cx_linked
                    .fatten(jsast::array(Vec::new()), t_arr0_over, t_slice_over, false)
                    .unwrap()
            ),
            "{ $b: [], $o: 0, $l: 0 }"
        );
    }

    #[test]
    fn u128_shift_folds_const_amount_and_omits_redundant_shr_mask() {
        use crate::lower::js::{ItemSummary, Plan};
        use crate::opts::{EcmaTarget, Opts, Profile};
        use mires_jir_ssa::repr::{Func, RBlock, RTerm};
        use rcgjs_object::item::JsName;
        use rcgjs_object::jir::semantic::{AbiSignature, ItemId, Signature};

        let interns = Interns::default();
        let t_u32 = TypeId(1);
        let t_u128 = TypeId(2);
        let t_i128 = TypeId(3);
        let mut table = TypeTable::new();
        table.insert(scalar_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            4,
            Some((false, 32)),
        ));
        for (id, signed) in [(2, false), (3, true)] {
            let mut d = scalar_desc(
                id,
                TypeKind::Integer {
                    signed,
                    width: rcgjs_object::jir::types::IntWidth::W128,
                },
                16,
                None,
            );
            d.js.int = Some(IntFacts {
                signed,
                width: rcgjs_object::jir::types::IntWidth::W128,
            });
            table.insert(d);
        }
        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 202,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: t_u32,
                abi: AbiSignature::default(),
            },
            values: IndexVec::new(),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
        };
        let plan = Plan::default();
        let summary = ItemSummary::synthetic_available(JsName::from("f"), None);
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });
        let mut cx = JsCx::new(&func, &plan, &table, &interns, &opts, &summary, None);

        let mk_shift = |op: BinaryOp, ty: TypeId, rhs: Expr| BinaryArgs {
            op,
            ty,
            rhs_ty: t_u32,
            result_ty: ty,
            lhs: jsast::id("a"),
            rhs,
            norm: U32Norm::Unsigned,
        };
        let u128_shr_const = cx
            .binary(mk_shift(BinaryOp::Shr, t_u128, jsast::num(64)))
            .unwrap();
        assert_eq!(jsast::expr_to_string(&u128_shr_const), "a >> 64n");
        assert_eq!(
            jsast::expr_to_string_styled_for_target(
                &u128_shr_const,
                jsast::Style::Readable,
                EcmaTarget::Es2018
            ),
            "a >> BigInt(\"64\")"
        );
        let i128_shr_const = cx
            .binary(mk_shift(BinaryOp::Shr, t_i128, jsast::num(64)))
            .unwrap();
        assert_eq!(
            jsast::expr_to_string(&i128_shr_const),
            "BigInt.asIntN(128, a >> 64n)"
        );
        let u128_shl_const = cx
            .binary(mk_shift(BinaryOp::Shl, t_u128, jsast::num(64)))
            .unwrap();
        assert_eq!(
            jsast::expr_to_string(&u128_shl_const),
            "BigInt.asUintN(128, a << 64n)"
        );
        let u128_shr_dyn = cx
            .binary(mk_shift(BinaryOp::Shr, t_u128, jsast::id("s")))
            .unwrap();
        assert_eq!(
            jsast::expr_to_string(&u128_shr_dyn),
            "a >> (BigInt(s) & 127n)"
        );

        let dev_opts = Opts::default();
        let mut cx_dev = JsCx::new(&func, &plan, &table, &interns, &dev_opts, &summary, None);
        let dev_u128_shr = cx_dev
            .binary(mk_shift(BinaryOp::Shr, t_u128, jsast::num(64)))
            .unwrap();
        assert_eq!(
            jsast::expr_to_string(&dev_u128_shr),
            "BigInt.asUintN(128, a >> (BigInt(64) & 127n))"
        );
    }
}
