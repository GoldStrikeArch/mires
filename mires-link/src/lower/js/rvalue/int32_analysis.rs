//! Overflow-pair carrier, `int32_only`, non-negative i31, and strict-i32 `u32` value analyses.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{Func, OpKind, ValueId};
use mires_jsast::jsast::BinOp as JsBinOp;
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{BinaryOp, CastKind, UnaryOp};
use mires_object::jir::types::{IntRepr, TypeId, TypeTable};

use super::super::value;

/// The JavaScript operator of an overflow-reporting operator, applied at full precision.
pub(super) fn overflow_operator(op: BinaryOp) -> Option<JsBinOp> {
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
pub(super) fn exact_overflow(table: &TypeTable, op: BinaryOp, ty: TypeId) -> bool {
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
pub(super) fn product_32(table: &TypeTable, op: BinaryOp, ty: TypeId) -> bool {
    op == BinaryOp::MulWithOverflow
        && table.int_repr(ty) == IntRepr::Number
        && table.int_info(ty).is_some_and(|(_, bits)| bits == 32)
}

/// How an overflow pair that is never built is spelled.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) enum PairCarrier {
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
pub(in super::super) struct CarriedPair {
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
pub(in super::super) fn carried_overflow_pairs(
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
///
/// When `optimized` is true, also recognizes `StoreThrough` writes into proven local `Uint32Array`
/// (`[u32; N]` with `N >= 8` zero-/uniform-initialized) elements, because TypedArray `[[Set]]`
/// performs `ToUint32` identically on signed `Int32` and unsigned `Uint32`.
pub(in super::super) fn int32_only_values(
    func: &Func,
    table: &TypeTable,
    interns: &mires_object::jir::interns::Interns,
    carried_pairs: &BTreeMap<ValueId, CarriedPair>,
    optimized: bool,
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
    let ta_u32_ptrs = if optimized {
        collect_local_u32_typed_array_ptrs(func, table, interns)
    } else {
        IndexVec::new()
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
                        OpKind::StoreThrough { ptr, v } => {
                            u == *v && u != *ptr && ta_u32_ptrs.get(*ptr).copied().unwrap_or(false)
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

/// Identifies element pointers (`&mut u32`) provably indexing a local `[u32; N]` (`N >= 8`)
/// allocated as a JS `Uint32Array` (`OpKind::Repeat`, all-zero `OpKind::Aggregate`, or uninit
/// `[MaybeUninit<u32>; N]` transmuted to `[u32; N]`, never overwritten by a non-TypedArray store).
/// Writing a signed `Int32` into such a pointer invokes `Uint32Array[[Set]]` (`ToUint32`), which
/// is bit-identical to writing `v >>> 0`.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass TypedArray provenance and cell-escape fixpoint for local [u32; N] arrays"
)]
fn collect_local_u32_typed_array_ptrs(
    func: &Func,
    table: &TypeTable,
    interns: &mires_object::jir::interns::Interns,
) -> IndexVec<ValueId, bool> {
    use mires_jir_ssa::repr::{Proj, Root};
    use mires_object::jir::types::TypeKind;

    let n_vals = func.values.len();
    let n_cells = func.cells.len();
    let is_ta_u32_array = |ty: TypeId| -> bool {
        let peeled = table.peeled(ty);
        let Some(desc) = table.get(peeled) else {
            return false;
        };
        let TypeKind::Array { element, length } = desc.kind else {
            return false;
        };
        (8..=0x7fff_ffff).contains(&length)
            && !table.needs_clone(element)
            && super::typed_array_ctor(table, element) == Some(("Uint32Array", false))
    };

    let mut const_zero = IndexVec::from_elem(false, n_vals);
    let mut ta_val = IndexVec::from_elem(false, n_vals);
    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            if matches!(
                op.kind,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar { bits: 0, .. })
            ) {
                const_zero[res] = true;
            }
        }
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            let res_ty = func.values[res].ty;
            if !is_ta_u32_array(res_ty) {
                continue;
            }
            let is_ta = match &op.kind {
                OpKind::Repeat { .. } => true,
                OpKind::Aggregate { fields, .. } => {
                    !fields.is_empty() && fields.iter().all(|&f| const_zero[f])
                }
                OpKind::Const(mires_object::jir::semantic::ConstTree::Aggregate(fields)) => {
                    !fields.is_empty()
                        && (fields
                            .iter()
                            .all(|t| matches!(t, mires_object::jir::semantic::ConstTree::Unit))
                            && table
                                .get(table.peeled(res_ty))
                                .is_some_and(|d| match d.kind {
                                    TypeKind::Array { element, .. } => {
                                        table.crosses_transparent_union(element)
                                    }
                                    _ => false,
                                }))
                }
                _ => false,
            };
            if is_ta {
                ta_val[res] = true;
            }
        }
    }
    // Collect per-cell stores and check whether any cell has a `RawView` or an escaping mutable
    // whole-array borrow (any use outside element indexing `BorrowView([Deref, Index|ConstIndex])`,
    // `Copy`/`Move`, or `Deref` reads).
    let mut cell_stores: IndexVec<mires_jir_ssa::repr::CellId, Vec<ValueId>> =
        IndexVec::from_elem(Vec::new(), n_cells);
    let mut cell_addr_tainted = IndexVec::from_elem(false, n_cells);
    let mut whole_cell_borrows: Vec<(ValueId, mires_jir_ssa::repr::CellId)> = Vec::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::CellStore { cell, v } => {
                    cell_stores[*cell].push(*v);
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path,
                    mutable: true,
                } if path.is_empty() => {
                    if let Some(res) = op.result {
                        whole_cell_borrows.push((res, *cell));
                    } else {
                        cell_addr_tainted[*cell] = true;
                    }
                }
                OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    cell_addr_tainted[*cell] = true;
                }
                _ => {}
            }
        }
    }
    let mut ref_owner: IndexVec<ValueId, Option<mires_jir_ssa::repr::CellId>> =
        IndexVec::from_elem(None, n_vals);
    if !whole_cell_borrows.is_empty() {
        for &(v, c) in &whole_cell_borrows {
            if !cell_addr_tainted[c] {
                ref_owner[v] = Some(c);
            }
        }
        loop {
            let mut grew = false;
            for block in &func.blocks {
                for op in block.all_ops() {
                    if let (Some(res), OpKind::Copy(src) | OpKind::Move(src)) =
                        (op.result, &op.kind)
                    {
                        if ref_owner[res].is_none() {
                            if let Some(c) = ref_owner[*src] {
                                ref_owner[res] = Some(c);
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
        for block in &func.blocks {
            block.term.for_each_use(|u| {
                if let Some(c) = ref_owner[u] {
                    cell_addr_tainted[c] = true;
                }
            });
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Copy(_) | OpKind::Move(_) | OpKind::Deref(_) => {}
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        ..
                    } if ref_owner[*v].is_some()
                        && matches!(
                            path.as_slice(),
                            [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. }]
                        ) => {}
                    other => {
                        other.for_each_use(|u| {
                            if let Some(c) = ref_owner[u] {
                                cell_addr_tainted[c] = true;
                            }
                        });
                    }
                }
            }
        }
    }
    // Joint fixpoint across `ta_val` (`Copy`/`Move`/`CellLoad`/same-layout `Transmute` e.g.
    // `[MaybeUninit<u32>; N] -> [u32; N]`) and `cell_ta` (cells whose every `CellStore` stores a
    // proven `ta_val` and whose address never escapes).
    let mut cell_ta = IndexVec::from_elem(false, n_cells);
    loop {
        let mut grew = false;
        for (c, stores) in cell_stores.iter_enumerated() {
            if !cell_ta[c]
                && !cell_addr_tainted[c]
                && !stores.is_empty()
                && stores
                    .iter()
                    .all(|&v| ta_val.get(v).copied().unwrap_or(false))
            {
                cell_ta[c] = true;
                grew = true;
            }
        }
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if ta_val[res] || !is_ta_u32_array(func.values[res].ty) {
                    continue;
                }
                let src_ta = match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        ta_val.get(*src).copied().unwrap_or(false)
                    }
                    OpKind::CellLoad(cell) => cell_ta[*cell],
                    OpKind::Cast {
                        kind: CastKind::Transmute | CastKind::Subtype,
                        v,
                        ..
                    } => ta_val.get(*v).copied().unwrap_or(false),
                    OpKind::Intrinsic { name, args, .. }
                        if args.len() == 1
                            && matches!(
                                interns.str(*name),
                                Some("transmute" | "transmute_unchecked")
                            ) =>
                    {
                        ta_val.get(args[0]).copied().unwrap_or(false)
                    }
                    _ => false,
                };
                if src_ta {
                    ta_val[res] = true;
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    let mut ta_arr_ref = IndexVec::from_elem(false, n_vals);
    for (v, owner) in ref_owner.iter_enumerated() {
        if let Some(c) = *owner {
            if cell_ta[c] {
                ta_arr_ref[v] = true;
            }
        }
    }

    let mut ptrs = IndexVec::from_elem(false, n_vals);
    let mut has_any = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            if let OpKind::BorrowView {
                root,
                path,
                mutable: true,
            } = &op.kind
            {
                let direct_elem = matches!(
                    path.as_slice(),
                    [Proj::Index(_) | Proj::ConstantIndex { .. }]
                ) && match *root {
                    Root::Value(v) => ta_val.get(v).copied().unwrap_or(false),
                    Root::Cell(c) => cell_ta[c],
                };
                let through_ref_elem = matches!(
                    path.as_slice(),
                    [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. }]
                ) && matches!(*root, Root::Value(v) if ta_arr_ref.get(v).copied().unwrap_or(false));
                if direct_elem || through_ref_elem {
                    ptrs[res] = true;
                    has_any = true;
                }
            }
        }
    }
    if has_any {
        loop {
            let mut grew = false;
            for block in &func.blocks {
                for op in block.all_ops() {
                    let Some(res) = op.result else { continue };
                    if ptrs[res] {
                        continue;
                    }
                    if let OpKind::Copy(src) | OpKind::Move(src) = &op.kind {
                        if ptrs.get(*src).copied().unwrap_or(false) {
                            ptrs[res] = true;
                            grew = true;
                        }
                    }
                }
            }
            if !grew {
                break;
            }
        }
    }
    ptrs
}

/// Unsigned 32-bit (`u32`/`usize`) SSA values provably in `[0, 0x7fff_ffff]` (bit 31 cleared),
/// where signed `Int32` and unsigned `Uint32` representations are bit-identical for EVERY consumer,
/// restricted to ops whose `int32_only` lowering omits `>>> 0` without emitting `| 0`
/// (`BitAnd`/`BitOr`/`BitXor`, lossless `u32`/`usize` casts, `Copy`/`Move`).
fn nonneg_i31_elidable_values(
    func: &Func,
    table: &TypeTable,
    interns: &mires_object::jir::interns::Interns,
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
            if let OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar { bits, .. }) =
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
    interns: &'a mires_object::jir::interns::Interns,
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
                    OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar { .. })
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
pub(in super::super) fn strict_i32_u32_values(
    func: &Func,
    table: &TypeTable,
    interns: &mires_object::jir::interns::Interns,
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
